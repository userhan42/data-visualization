from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
LOCAL_DATA_DIR = BASE_DIR / "data"
EXTERNAL_DATA_DIR = Path(r"D:\可视化实验")

MEDAL_TABLE_NAME = "成都大运会奖牌榜.csv"
DETAIL_TABLE_NAME = "成都大运会奖牌榜奖牌明细.csv"

MEDAL_ORDER = ["金牌", "银牌", "铜牌"]
MEDAL_COUNT_COLUMNS = {"金牌": "金牌数", "银牌": "银牌数", "铜牌": "铜牌数"}
MEDAL_COLORS = {"金牌": "#D4AF37", "银牌": "#A7A9AC", "铜牌": "#B87333"}
EVENT_DEDUPE_COLUMNS = ["国际编码", "日期", "比赛类别", "比赛项目", "奖牌"]


st.set_page_config(page_title="成都大运会奖牌数据可视化", page_icon="🏅", layout="wide")


@st.cache_data(show_spinner=False)
def read_csv_with_fallback(file_name: str) -> pd.DataFrame:
    candidates = [
        BASE_DIR / file_name,
        LOCAL_DATA_DIR / file_name,
        EXTERNAL_DATA_DIR / file_name,
    ]
    for path in candidates:
        if path.exists():
            for encoding in ("utf-8-sig", "gb18030", "gbk", "utf-8"):
                try:
                    return pd.read_csv(path, encoding=encoding)
                except UnicodeDecodeError:
                    continue
            return pd.read_csv(path)
    raise FileNotFoundError(f"未找到数据文件：{file_name}")


@st.cache_data(show_spinner=False)
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    medal_df = read_csv_with_fallback(MEDAL_TABLE_NAME)
    detail_df = read_csv_with_fallback(DETAIL_TABLE_NAME)

    for col in ["排名", "金牌数", "银牌数", "铜牌数", "奖牌总数"]:
        medal_df[col] = pd.to_numeric(medal_df[col], errors="coerce").fillna(0).astype(int)

    detail_df["日期"] = pd.to_datetime(detail_df["日期"].astype(str), format="%Y%m%d", errors="coerce")
    detail_df = detail_df.merge(
        medal_df[["国际编码", "中文名称", "英文名称"]],
        on="国际编码",
        how="left",
    )
    detail_df["中文名称"] = detail_df["中文名称"].fillna(detail_df["国际编码"])
    detail_df["英文名称"] = detail_df["英文名称"].fillna(detail_df["国际编码"])
    return medal_df, detail_df


def make_event_detail(detail: pd.DataFrame) -> pd.DataFrame:
    return detail.drop_duplicates(EVENT_DEDUPE_COLUMNS).copy()


def build_country_summary(source: pd.DataFrame, medal_df: pd.DataFrame) -> pd.DataFrame:
    columns = ["筛选排名", "国际编码", "中文名称", "英文名称", "金牌数", "银牌数", "铜牌数", "奖牌总数", "原始排名"]
    if source.empty:
        return pd.DataFrame(columns=columns)

    counts = (
        source.groupby(["国际编码", "中文名称", "英文名称", "奖牌"], as_index=False)
        .size()
        .rename(columns={"size": "数量"})
    )
    summary = (
        counts.pivot_table(
            index=["国际编码", "中文名称", "英文名称"],
            columns="奖牌",
            values="数量",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
        .rename(columns=MEDAL_COUNT_COLUMNS)
    )
    for medal in MEDAL_ORDER:
        col = MEDAL_COUNT_COLUMNS[medal]
        if col not in summary.columns:
            summary[col] = 0

    summary["奖牌总数"] = summary[["金牌数", "银牌数", "铜牌数"]].sum(axis=1).astype(int)
    summary = summary[summary["奖牌总数"] > 0].copy()
    summary = summary.sort_values(["奖牌总数", "金牌数", "银牌数", "铜牌数"], ascending=False)
    summary.insert(0, "筛选排名", range(1, len(summary) + 1))
    return summary.merge(
        medal_df[["国际编码", "排名"]].rename(columns={"排名": "原始排名"}),
        on="国际编码",
        how="left",
    )


def build_medal_long(summary: pd.DataFrame, selected_medals: list[str]) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame(columns=["中文名称", "国际编码", "奖牌类型", "数量"])
    value_vars = [MEDAL_COUNT_COLUMNS[m] for m in selected_medals if MEDAL_COUNT_COLUMNS[m] in summary.columns]
    long_df = summary.melt(
        id_vars=["中文名称", "国际编码"],
        value_vars=value_vars,
        var_name="奖牌类型",
        value_name="数量",
    )
    long_df["奖牌类型"] = long_df["奖牌类型"].str.replace("数", "", regex=False)
    return long_df[long_df["数量"] > 0]


def category_counts(source: pd.DataFrame, limit: int) -> pd.DataFrame:
    counts = (
        source.groupby("比赛类别", as_index=False)
        .size()
        .rename(columns={"size": "数量"})
        .sort_values("数量", ascending=False)
    )
    shown = counts.head(limit).copy()
    other_count = int(counts.iloc[limit:]["数量"].sum())
    if other_count > 0:
        shown = pd.concat([shown, pd.DataFrame([{"比赛类别": "其他", "数量": other_count}])], ignore_index=True)
    return shown


def heatmap_frame(source: pd.DataFrame) -> pd.DataFrame:
    if source.empty:
        return pd.DataFrame()
    top_countries = (
        source.groupby(["国际编码", "中文名称"], as_index=False)
        .size()
        .rename(columns={"size": "数量"})
        .sort_values("数量", ascending=False)
        .head(12)
    )
    top_categories = (
        source.groupby("比赛类别", as_index=False)
        .size()
        .rename(columns={"size": "数量"})
        .sort_values("数量", ascending=False)
        .head(12)["比赛类别"]
        .tolist()
    )
    heat_source = source[
        source["国际编码"].isin(top_countries["国际编码"])
        & source["比赛类别"].isin(top_categories)
    ]
    return (
        heat_source.pivot_table(
            index="中文名称",
            columns="比赛类别",
            values="奖牌",
            aggfunc="count",
            fill_value=0,
        )
        .reindex(top_countries["中文名称"])
        .fillna(0)
    )


def section_note(title: str, text: str) -> None:
    st.markdown(
        f"""
        <div class="note-block">
            <div class="note-title">{title}</div>
            <div class="note-text">{text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <style>
    .block-container { padding-top: 1.3rem; padding-bottom: 2rem; }
    h1, h2, h3 { letter-spacing: 0; }
    .metric-card {
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 16px 18px;
        background: #FFFFFF;
    }
    .metric-label { color: #64748B; font-size: 0.9rem; margin-bottom: 6px; }
    .metric-value { color: #111827; font-size: 1.75rem; font-weight: 700; line-height: 1.1; }
    .note-block {
        border-left: 4px solid #2563EB;
        background: #F8FAFC;
        padding: 13px 16px;
        margin: 8px 0 18px;
    }
    .note-title { font-weight: 700; color: #0F172A; margin-bottom: 4px; }
    .note-text { color: #475569; font-size: 0.95rem; line-height: 1.65; }
    </style>
    """,
    unsafe_allow_html=True,
)


try:
    medal_df, detail_df = load_data()
except Exception as exc:
    st.error(f"数据加载失败：{exc}")
    st.stop()


st.title("成都大运会奖牌数据可视化")
st.caption("基于奖牌榜与奖牌明细数据，分别展示赛事奖牌去重口径和运动员记录聚合口径。")

with st.sidebar:
    st.header("筛选条件")
    max_rank = int(medal_df["排名"].max())
    top_n = st.slider("奖牌榜展示范围", min_value=5, max_value=min(50, max_rank), value=15, step=1)
    selected_medals = st.multiselect("奖牌类型", MEDAL_ORDER, default=MEDAL_ORDER)
    category_options = sorted(detail_df["比赛类别"].dropna().unique().tolist())
    selected_categories = st.multiselect("比赛类别", category_options, default=category_options)
    date_min = detail_df["日期"].min().date()
    date_max = detail_df["日期"].max().date()
    selected_dates = st.date_input("日期范围", value=(date_min, date_max), min_value=date_min, max_value=date_max)
    chart_theme = st.selectbox("图表配色", ["清爽蓝绿", "暖色强调", "经典蓝"], index=0)

if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
    start_date, end_date = selected_dates
else:
    start_date, end_date = date_min, date_max

record_detail = detail_df[
    detail_df["奖牌"].isin(selected_medals)
    & detail_df["比赛类别"].isin(selected_categories)
    & (detail_df["日期"].dt.date >= start_date)
    & (detail_df["日期"].dt.date <= end_date)
].copy()
event_detail = make_event_detail(record_detail)

event_summary = build_country_summary(event_detail, medal_df)
record_summary = build_country_summary(record_detail, medal_df)
ranked_event = event_summary.head(top_n).copy()
ranked_record = record_summary.head(top_n).copy()

palette_map = {
    "清爽蓝绿": px.colors.qualitative.Set2,
    "暖色强调": px.colors.qualitative.Safe,
    "经典蓝": px.colors.qualitative.Plotly,
}
palette = palette_map[chart_theme]

metrics = [
    ("去重后奖牌数", f"{len(event_detail):,}"),
    ("运动员记录数", f"{len(record_detail):,}"),
    ("国家/地区", f"{record_detail['国际编码'].nunique():,}"),
    ("比赛类别", f"{record_detail['比赛类别'].nunique():,}"),
]
for col, (label, value) in zip(st.columns(4), metrics):
    with col:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()
st.subheader("图表展示区")

tab_overview, tab_trend, tab_structure, tab_heatmap = st.tabs(["奖牌榜对比", "时间趋势", "项目结构", "热力分布"])

with tab_overview:
    if record_detail.empty:
        st.warning("当前筛选条件下没有可展示的奖牌数据。")
    else:
        st.markdown("#### 柱状图：国家/地区奖牌构成")
        left, right = st.columns(2)
        with left:
            fig_event_bar = px.bar(
                build_medal_long(ranked_event, selected_medals),
                x="中文名称",
                y="数量",
                color="奖牌类型",
                color_discrete_map=MEDAL_COLORS,
                barmode="stack",
                title=f"赛事奖牌唯一记录去重 Top {len(ranked_event)}",
                labels={"中文名称": "国家/地区", "数量": "去重后奖牌数"},
            )
            fig_event_bar.update_layout(height=500, legend_title_text="奖牌类型", xaxis_tickangle=-35)
            st.plotly_chart(fig_event_bar, use_container_width=True)
        with right:
            fig_record_bar = px.bar(
                build_medal_long(ranked_record, selected_medals),
                x="中文名称",
                y="数量",
                color="奖牌类型",
                color_discrete_map=MEDAL_COLORS,
                barmode="stack",
                title=f"运动员记录聚合 Top {len(ranked_record)}",
                labels={"中文名称": "国家/地区", "数量": "运动员奖牌记录数"},
            )
            fig_record_bar.update_layout(height=500, legend_title_text="奖牌类型", xaxis_tickangle=-35)
            st.plotly_chart(fig_record_bar, use_container_width=True)

        st.markdown("#### 散点图：金牌数与总量关系")
        left, right = st.columns(2)
        with left:
            fig_event_scatter = px.scatter(
                event_summary,
                x="金牌数",
                y="奖牌总数",
                size="奖牌总数",
                color="筛选排名",
                hover_name="中文名称",
                hover_data=["银牌数", "铜牌数", "原始排名"],
                color_continuous_scale="Viridis_r",
                title="赛事奖牌唯一记录去重",
                labels={"奖牌总数": "去重后奖牌数", "筛选排名": "筛选排名"},
            )
            fig_event_scatter.update_layout(height=480)
            st.plotly_chart(fig_event_scatter, use_container_width=True)
        with right:
            fig_record_scatter = px.scatter(
                record_summary,
                x="金牌数",
                y="奖牌总数",
                size="奖牌总数",
                color="筛选排名",
                hover_name="中文名称",
                hover_data=["银牌数", "铜牌数", "原始排名"],
                color_continuous_scale="Viridis_r",
                title="运动员记录聚合",
                labels={"奖牌总数": "运动员奖牌记录数", "筛选排名": "筛选排名"},
            )
            fig_record_scatter.update_layout(height=480)
            st.plotly_chart(fig_record_scatter, use_container_width=True)

        section_note(
            "口径说明",
            "左侧图表按“国家/地区 + 日期 + 比赛类别 + 比赛项目 + 奖牌”去重，更接近正式奖牌榜；右侧图表保留每名运动员的奖牌记录，团体项目会按队员人数累计。",
        )

with tab_trend:
    if record_detail.empty:
        st.warning("当前筛选条件下没有可展示的奖牌明细。")
    else:
        left, right = st.columns(2)
        for col, source, title, y_label in [
            (left, event_detail, "每日奖牌趋势：赛事奖牌唯一记录去重", "去重后奖牌数"),
            (right, record_detail, "每日奖牌趋势：运动员记录聚合", "运动员奖牌记录数"),
        ]:
            trend = (
                source.groupby(["日期", "奖牌"], as_index=False)
                .size()
                .rename(columns={"size": "数量"})
                .sort_values("日期")
            )
            with col:
                fig_line = px.line(
                    trend,
                    x="日期",
                    y="数量",
                    color="奖牌",
                    markers=True,
                    color_discrete_map=MEDAL_COLORS,
                    title=title,
                    labels={"日期": "日期", "数量": y_label},
                )
                fig_line.update_layout(height=500, legend_title_text="奖牌类型")
                st.plotly_chart(fig_line, use_container_width=True)
        section_note("趋势说明", "两张折线图使用同一组筛选条件，但左图去除团体项目队员重复记录，右图保留运动员级记录。")

with tab_structure:
    if record_detail.empty:
        st.warning("当前筛选条件下没有可展示的奖牌明细。")
    else:
        max_items = min(20, max(event_detail["比赛类别"].nunique(), record_detail["比赛类别"].nunique()))
        pie_limit = st.slider("饼图显示项目类别数量", min_value=1, max_value=max_items, value=min(10, max_items))
        left, right = st.columns(2)
        with left:
            fig_event_pie = px.pie(
                category_counts(event_detail, pie_limit),
                names="比赛类别",
                values="数量",
                title="比赛类别分布：赛事奖牌唯一记录去重",
                color_discrete_sequence=palette,
                hole=0.35,
            )
            fig_event_pie.update_traces(textposition="inside", textinfo="percent+label")
            fig_event_pie.update_layout(height=520)
            st.plotly_chart(fig_event_pie, use_container_width=True)
        with right:
            fig_record_pie = px.pie(
                category_counts(record_detail, pie_limit),
                names="比赛类别",
                values="数量",
                title="比赛类别分布：运动员记录聚合",
                color_discrete_sequence=palette,
                hole=0.35,
            )
            fig_record_pie.update_traces(textposition="inside", textinfo="percent+label")
            fig_record_pie.update_layout(height=520)
            st.plotly_chart(fig_record_pie, use_container_width=True)

        section_note("结构说明", "左图按赛事奖牌去重后统计比赛类别占比；右图按运动员记录统计，团体项目对应类别的占比可能更高。")

with tab_heatmap:
    if record_detail.empty:
        st.warning("当前筛选条件下没有可展示的奖牌明细。")
    else:
        left, right = st.columns(2)
        with left:
            event_heat = heatmap_frame(event_detail)
            fig_event_heat = px.imshow(
                event_heat,
                text_auto=True,
                color_continuous_scale="YlGnBu",
                aspect="auto",
                title="热力图：赛事奖牌唯一记录去重",
                labels={"x": "比赛类别", "y": "国家/地区", "color": "去重后奖牌数"},
            )
            fig_event_heat.update_layout(height=620)
            st.plotly_chart(fig_event_heat, use_container_width=True)
        with right:
            record_heat = heatmap_frame(record_detail)
            fig_record_heat = px.imshow(
                record_heat,
                text_auto=True,
                color_continuous_scale="YlOrRd",
                aspect="auto",
                title="热力图：运动员记录聚合",
                labels={"x": "比赛类别", "y": "国家/地区", "color": "运动员奖牌记录数"},
            )
            fig_record_heat.update_layout(height=620)
            st.plotly_chart(fig_record_heat, use_container_width=True)
        section_note("热力说明", "两张热力图展示同一筛选条件下国家/地区与比赛类别的交叉分布，左图为去重奖牌数，右图为运动员记录数。")

st.divider()
st.subheader("数据说明区")

with st.expander("数据集与统计口径说明", expanded=True):
    st.write(
        """
        本应用使用两个 CSV 数据集：
        - `成都大运会奖牌榜.csv`：提供国家/地区名称和原始奖牌榜排名。
        - `成都大运会奖牌榜奖牌明细.csv`：包含日期、国家/地区编码、运动员、比赛类别、比赛项目和奖牌类型。

        统计口径：
        - 赛事奖牌唯一记录去重：同一 `国家/地区 + 日期 + 比赛类别 + 比赛项目 + 奖牌` 只计 1 次。
        - 运动员记录聚合：保留明细表中每名运动员的奖牌记录，团体项目会累计多名队员。
        """
    )

with st.expander("筛选后数据预览"):
    preview_event, preview_record_summary, preview_record = st.tabs(["去重奖牌榜", "运动员记录奖牌榜", "筛选后明细"])
    with preview_event:
        st.dataframe(event_summary, use_container_width=True, hide_index=True)
    with preview_record_summary:
        st.dataframe(record_summary, use_container_width=True, hide_index=True)
    with preview_record:
        st.dataframe(record_detail, use_container_width=True, hide_index=True)
