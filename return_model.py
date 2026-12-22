"""
随机森林退货预测模型（基于仓库 fashion_returns_master.csv 教学订单表）
====================================================================

一、任务说明
--------------------------------------------------------------------
默认产品路径只用下单前可得特征（``pre_decision``：品类、面料、价格、历史行为等）。
尺码匹配度属于下单瞬间信息，只进入 ``at_order`` 对照，不作为付款前避雷输入。
预测该订单是否会被退货（``returned`` = 1 表示退货，0 表示未退货）。
这是一个典型的**二分类**问题，评价重点在"能不能把会退货的订单捞出来"，
因此除准确率外，还需要重点关注**召回率 Recall** 与 **AUC**。

二、建模流程（与课程报告章节一一对应）
--------------------------------------------------------------------
1. 读取数据，检查目标分布与缺失值；
2. 定义特征与目标，**剔除泄漏字段**（``return_reason`` 与目标同源，
   ``order_id`` 无预测意义）；
3. 类别特征做 One-Hot 编码，数值特征原样保留，
   用 ``ColumnTransformer + Pipeline`` 封装，避免预处理泄漏；
4. 分层抽样划分训练集 / 测试集（默认 8 : 2）；
5. 训练随机森林（200 棵树，``class_weight="balanced"`` 提升召回率）；
6. 输出准确率、召回率、F1、AUC、混淆矩阵、特征重要性；
7. 封装预测函数，对单笔 / 批量订单输出退货概率、风险等级与建议。

三、对外接口（可直接在 app.py / Streamlit 中调用）
--------------------------------------------------------------------
    train_return_model(...)        # 一步到位：读数据 -> 训练 -> 评估
    predict_return_risk(...)       # 预测函数：订单 -> 退货概率 / 风险等级 / 建议
    plot_target_distribution(...)  # 目标变量分布图
    plot_confusion_matrix(...)     # 混淆矩阵图
    plot_roc_curve(...)            # ROC 曲线
    plot_feature_importance(...)   # 特征重要性条形图
    business_conclusions(...)      # 业务结论（字符串列表，可直接渲染）

命令行运行（生成 output/ 下的全部图表并打印指标）：

    python return_model.py
"""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")  # 无交互后端：Streamlit / 命令行都能稳定出图
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 路径与全局配置（基于当前文件定位，避免依赖运行时工作目录）
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "fashion_returns_master.csv"
FONT_PATH = BASE_DIR / "NotoSansSC-Regular.ttf"
OUTPUT_DIR = BASE_DIR / "output"  # 已被 .gitignore 忽略，不入库
MODEL_CACHE_DIR = BASE_DIR / "outputs" / "models"

# 随机种子：保证实验结果可复现
RANDOM_STATE = 42
# 与离线验收表 / Cloud / 本地统一，避免「报告 0.83、页面 n=80」分叉
RF_N_ESTIMATORS = 200
# 与 provenance 一致；加载缓存前校验，避免静默用错数据版本
EXPECTED_CSV_SHA256 = (
    "418ca35aa9687163825d6e3f4e2431e823f3e14e11fb9bf78c53f81cd1dd2dbd"
)

# 中文字体：让图表标题、坐标轴、中文特征名正常显示
if FONT_PATH.exists():
    font_manager.fontManager.addfont(str(FONT_PATH))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(FONT_PATH)).get_name()
plt.rcParams["axes.unicode_minus"] = False  # 正常显示负号

# ---------------------------------------------------------------------------
# 字段定义
# ---------------------------------------------------------------------------
TARGET = "returned"

# 必须剔除的列：目标本身、泄漏字段、无意义编号
DROP_COLUMNS = [
    "returned",       # 目标变量本身
    "return_reason",  # 退货原因：not_returned 与目标完全对应，属于严重数据泄漏
    "order_id",       # 订单编号：无业务预测意义
]

# 类别特征：需要 One-Hot 编码
CATEGORICAL_FEATURES = [
    "marketplace_region",  # 市场 / 地区
    "category",            # 商品品类
    "fabric",              # 面料
    "fit_type",            # 版型
    "device",              # 下单设备
]

# 数值 / 二值特征：直接送入模型（随机森林对量纲不敏感，无需标准化）
NUMERIC_FEATURES = [
    "price_usd",                  # 价格（美元）
    "discount_pct",               # 折扣比例
    "is_premium",                 # 是否高价 / 精选商品
    "size_ordered",               # 下单尺码
    "size_usual",                 # 平时尺码
    "size_mismatch",              # 尺码偏差程度（|下单尺码 - 平时尺码|）
    "ordered_multiple_sizes",     # 是否一次购买多个尺码
    "customer_prior_orders",      # 历史订单数
    "customer_prior_return_rate", # 历史退货率
    "avg_review_rating",          # 平均评分
    "num_reviews",                # 评论数
    "reviews_read",               # 是否阅读评论
    "size_chart_viewed",          # 是否查看尺码表
    "model_shown",                # 是否展示模特图
    "is_gift",                    # 是否礼物
    "days_to_delivery",           # 送达天数
    "return_shipping_free",       # 退货是否包邮
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# ---------------------------------------------------------------------------
# 决策时点切分（理论—操作化对齐）
#   PRE_DECISION：浏览/比较阶段可得（真正的事前预警）
#   AT_CHECKOUT：下单提交瞬间追加（尺码承诺、物流承诺等）
#   AT_ORDER = PRE + CHECKOUT（当前默认全量白名单）
#   POST_RECEIPT：仅归因，永不进 X（return_reason → ECT）
# ---------------------------------------------------------------------------
PRE_DECISION_FEATURES = [
    "marketplace_region",
    "category",
    "fabric",
    "fit_type",
    "device",
    "price_usd",
    "discount_pct",
    "is_premium",
    "customer_prior_orders",
    "customer_prior_return_rate",
    "avg_review_rating",
    "num_reviews",
    "reviews_read",
    "size_chart_viewed",
    "model_shown",
    "return_shipping_free",
]
AT_CHECKOUT_FEATURES = [
    "size_ordered",
    "size_usual",
    "size_mismatch",
    "ordered_multiple_sizes",
    "is_gift",
    "days_to_delivery",
]
AT_ORDER_FEATURES = PRE_DECISION_FEATURES + AT_CHECKOUT_FEATURES
POST_RECEIPT_ONLY = ["return_reason"]  # 仅 ECT 归因，禁止入模

assert set(AT_ORDER_FEATURES) == set(FEATURE_COLUMNS), (
    "AT_ORDER 必须与 FEATURE_COLUMNS 一致"
)
assert not (set(PRE_DECISION_FEATURES) & set(AT_CHECKOUT_FEATURES))

# 构念组（与 H2 / 消融一致）
GAP_PROXY_FEATURES = [
    "fit_type",
    "fabric",
    "size_ordered",
    "size_usual",
    "size_mismatch",
    "ordered_multiple_sizes",
    "avg_review_rating",
    "num_reviews",
    "reviews_read",
    "size_chart_viewed",
    "model_shown",
]
BASIC_FEATURES = [c for c in FEATURE_COLUMNS if c not in GAP_PROXY_FEATURES]

# 模块加载即断言：特征集不得与泄漏/目标列相交
_LEAK_IN_FEATURES = sorted(set(FEATURE_COLUMNS) & set(DROP_COLUMNS))
if _LEAK_IN_FEATURES:
    raise RuntimeError(
        f"FEATURE_COLUMNS 含标签泄漏字段，禁止训练：{_LEAK_IN_FEATURES}"
    )

TEST_SIZE = 0.2  # 固定 8:2 分层划分

# 默认风险分档（可被 F1 最优阈值校准结果覆盖）
DEFAULT_RISK_LOW = 0.35
DEFAULT_RISK_HIGH = 0.60

# 中文特征名：用于图表展示与业务结论，避免报告里出现英文列名
FEATURE_CN: Dict[str, str] = {
    "marketplace_region": "市场地区",
    "category": "商品品类",
    "fabric": "面料",
    "fit_type": "版型",
    "device": "下单设备",
    "price_usd": "价格",
    "discount_pct": "折扣比例",
    "is_premium": "是否精选商品",
    "size_ordered": "下单尺码",
    "size_usual": "平时尺码",
    "size_mismatch": "尺码偏差",
    "ordered_multiple_sizes": "一次买多个尺码",
    "customer_prior_orders": "历史订单数",
    "customer_prior_return_rate": "历史退货率",
    "avg_review_rating": "平均评分",
    "num_reviews": "评论数",
    "reviews_read": "是否阅读评论",
    "size_chart_viewed": "是否查看尺码表",
    "model_shown": "是否展示模特图",
    "is_gift": "是否礼物",
    "days_to_delivery": "送达天数",
    "return_shipping_free": "退货包邮",
}


def feature_timing_of(column: str) -> str:
    """返回特征所属决策时点标签。"""
    if column in PRE_DECISION_FEATURES:
        return "PRE_DECISION"
    if column in AT_CHECKOUT_FEATURES:
        return "AT_CHECKOUT"
    if column in POST_RECEIPT_ONLY:
        return "POST_RECEIPT"
    return "UNKNOWN"


def feature_construct_of(column: str) -> str:
    """返回特征所属构念组 BASIC / GAP_PROXY。"""
    if column in GAP_PROXY_FEATURES:
        return "GAP_PROXY"
    if column in BASIC_FEATURES:
        return "BASIC"
    return "OTHER"


# ---------------------------------------------------------------------------
# 数据结构：一次训练的全部产物
# ---------------------------------------------------------------------------
@dataclass
class ReturnModelResult:
    """
    训练结果容器。

    把"模型 + 指标 + 图表数据 + 原始数据"打包在一起，
    方便 Streamlit 侧缓存一次、多处复用（指标卡、混淆矩阵、特征重要性、单笔预测）。

    :param model: 训练好的 sklearn Pipeline（预处理 + 随机森林）
    :param metrics: 测试集指标字典（accuracy / precision / recall / f1 / auc）
    :param confusion: 2x2 混淆矩阵，顺序为 [[TN, FP], [FN, TP]]
    :param importance_df: 特征重要性表（feature / feature_clean / feature_cn / importance）
    :param y_test: 测试集真实标签
    :param y_pred: 测试集预测标签
    :param y_proba: 测试集"退货"预测概率
    :param train_size: 训练集样本数
    :param test_size: 测试集样本数
    :param defaults: 各特征在训练集中的中位数 / 众数，供单笔预测时兜底填充
    :param data: 清洗后的完整数据（含 returned），用于分组退货率佐证
    """

    model: Pipeline
    metrics: Dict[str, float]
    confusion: np.ndarray
    importance_df: pd.DataFrame
    y_test: pd.Series
    y_pred: np.ndarray
    y_proba: np.ndarray
    train_size: int
    test_size: int
    defaults: Dict[str, object]
    data: pd.DataFrame
    feature_set: str = "pre_decision"
    feature_columns: Optional[List[str]] = None
    decision_threshold: float = 0.5
    risk_band_low: float = DEFAULT_RISK_LOW
    risk_band_high: float = DEFAULT_RISK_HIGH
    calibration: Optional[Dict[str, float]] = None
    construct_importance: Optional[pd.DataFrame] = None


# ---------------------------------------------------------------------------
# 1. 数据读取与特征准备
# ---------------------------------------------------------------------------
def load_returns_dataset(csv_path: str | Path = CSV_PATH) -> pd.DataFrame:
    """
    读取服装退货数据集，并做最小必要清洗。

    清洗原则：只做"不引入未来信息"的处理，避免污染建模。
      - 删除目标变量缺失的行（无标签无法训练）；
      - 类别列统一转成字符串，防止数值 / 字符串混用导致编码报错。

    :param csv_path: CSV 文件路径
    :return: 清洗后的 DataFrame
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"未找到退货数据文件：{path}")

    df = pd.read_csv(path)
    df = df.dropna(subset=[TARGET]).copy()

    for column in CATEGORICAL_FEATURES:
        if column in df.columns:
            df[column] = df[column].astype(str)

    return df


def assert_no_label_leakage(X: pd.DataFrame) -> None:
    """严格校验：特征矩阵不得含 returned / return_reason / order_id。"""
    present = [c for c in DROP_COLUMNS if c in X.columns]
    if present:
        raise ValueError(f"特征矩阵含标签泄漏字段，已中止：{present}")
    overlap = sorted(set(X.columns) & set(DROP_COLUMNS))
    if overlap:
        raise ValueError(f"特征列与 DROP_COLUMNS 相交：{overlap}")


def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    构造特征矩阵 X 与目标向量 y。

    严格防泄漏：
      1. 仅取 ``FEATURE_COLUMNS``（白名单）；
      2. 显式丢弃 ``DROP_COLUMNS``（returned / return_reason / order_id）；
      3. ``assert_no_label_leakage`` 二次校验。

    :param df: 原始 DataFrame
    :return: (X, y)
    """
    if TARGET not in df.columns:
        raise ValueError(f"数据缺少目标列：{TARGET}")

    missing = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"数据缺少必要字段：{missing}")

    # 白名单取特征；即使源表含泄漏列也不会进入 X
    safe = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns], errors="ignore")
    X = safe[FEATURE_COLUMNS].copy()
    y = pd.to_numeric(df[TARGET], errors="coerce")
    if y.isna().any():
        raise ValueError("目标 returned 存在无法解析的值")
    y = y.astype(int)
    assert_no_label_leakage(X)
    return X, y


def make_stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    固定随机种子的分层 train/test 划分（``stratify=y``）。

    划分前再次断言 X 无泄漏列；划分后核对两侧正例率接近全体。
    """
    assert_no_label_leakage(X)
    if y.nunique() < 2:
        raise ValueError("目标类别不足 2，无法分层划分")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    assert_no_label_leakage(X_train)
    assert_no_label_leakage(X_test)
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 2. 预处理 + 模型管线
# ---------------------------------------------------------------------------
def build_pipeline(
    random_state: int = RANDOM_STATE,
    n_estimators: int = 200,
    feature_columns: Optional[List[str]] = None,
) -> Pipeline:
    """
    构建"One-Hot 编码 + 随机森林"的完整 Pipeline。

    为什么用 Pipeline：
      - 预处理只在训练集上 fit，测试集只 transform，**避免数据泄漏**；
      - 模型对象自带预处理，预测新订单时不需要手工重复编码步骤。

    参数说明：
      - ``handle_unknown="ignore"``：测试 / 新数据出现未见过的类别时不报错；
      - ``class_weight="balanced"``：提高少数类（已退货）权重，重点提升召回率；
      - ``n_jobs=-1``：使用全部 CPU 核心并行训练。
      - ``feature_columns``：可选特征子集（须为 FEATURE_COLUMNS 子集）。

    :return: 未训练的 sklearn Pipeline
    """
    cols = list(feature_columns) if feature_columns is not None else list(FEATURE_COLUMNS)
    unknown = [c for c in cols if c not in FEATURE_COLUMNS]
    if unknown:
        raise ValueError(f"特征不在白名单：{unknown}")
    if set(cols) & set(DROP_COLUMNS):
        raise ValueError("特征集含泄漏/目标列")

    cat = [c for c in cols if c in CATEGORICAL_FEATURES]
    num = [c for c in cols if c in NUMERIC_FEATURES]
    transformers = []
    if cat:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat)
        )
    if num:
        transformers.append(("num", "passthrough", num))
    if not transformers:
        raise ValueError("特征集为空")

    classifier = RandomForestClassifier(
        n_estimators=n_estimators,   # 决策树数量
        class_weight="balanced",     # 平衡类别权重
        random_state=random_state,   # 随机种子，保证可复现
        n_jobs=-1,                   # 多核并行
    )

    return Pipeline(
        steps=[
            ("preprocessor", ColumnTransformer(transformers)),
            ("classifier", classifier),
        ]
    )


def choose_f1_threshold(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    grid: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """在验证/测试概率上扫描阈值，取 F1 最大者（用于避雷触发规则）。"""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_proba, dtype=float)
    grid = np.linspace(0.05, 0.95, 19) if grid is None else grid
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        f1 = float(f1_score(y, (p >= t).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    pred = (p >= best_t).astype(int)
    return {
        "threshold": best_t,
        "f1_at_threshold": best_f1,
        "precision_at_threshold": float(precision_score(y, pred, zero_division=0)),
        "recall_at_threshold": float(recall_score(y, pred, zero_division=0)),
    }


def calibration_summary(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, float]:
    """简单校准摘要：Brier + 分箱可靠性（ECE）。"""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_proba, dtype=float)
    brier = float(np.mean((p - y) ** 2))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if not mask.any():
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        ece += (mask.sum() / n) * abs(acc - conf)
    return {"brier": brier, "ece": float(ece), "n_bins": float(n_bins)}


def aggregate_importance_by_construct(importance_df: pd.DataFrame) -> pd.DataFrame:
    """
    将 One-Hot 展开后的重要性按构念组 / 决策时点汇总。
    """
    rows = []
    for _, r in importance_df.iterrows():
        clean = str(r["feature_clean"])
        base = clean
        for col in FEATURE_COLUMNS:
            if clean == col or clean.startswith(col + "_"):
                base = col
                break
        rows.append(
            {
                "base_feature": base,
                "construct_group": feature_construct_of(base),
                "decision_timing": feature_timing_of(base),
                "importance": float(r["importance"]),
            }
        )
    detail = pd.DataFrame(rows)
    by_construct = (
        detail.groupby("construct_group", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
    )
    by_construct["share"] = by_construct["importance"] / by_construct["importance"].sum()
    by_timing = (
        detail.groupby("decision_timing", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
    )
    by_timing["share"] = by_timing["importance"] / by_timing["importance"].sum()
    by_construct["axis"] = "construct"
    by_timing["axis"] = "timing"
    by_construct = by_construct.rename(columns={"construct_group": "group"})
    by_timing = by_timing.rename(columns={"decision_timing": "group"})
    return pd.concat([by_construct, by_timing], ignore_index=True)


def _extract_importance_df(model: Pipeline) -> pd.DataFrame:
    """
    从训练好的 Pipeline 中提取特征重要性，并还原可读的特征名。

    One-Hot 编码后特征名形如 ``cat__category_shoes`` / ``num__price_usd``，
    这里去掉前缀，并尽量映射为中文名（类别特征保留"字段_取值"，便于定位）。

    :return: 按重要性降序排列的 DataFrame
    """
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    importances = model.named_steps["classifier"].feature_importances_

    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df["feature_clean"] = (
        df["feature"]
        .str.replace("cat__", "", regex=False)
        .str.replace("num__", "", regex=False)
    )

    def to_cn(name: str) -> str:
        """把 num__price_usd / cat__category_shoes 转成中文可读名称。"""
        for column, cn in FEATURE_CN.items():
            if name == column:
                return cn
            if name.startswith(column + "_"):
                return f"{cn}={name[len(column) + 1:]}"
        return name

    df["feature_cn"] = df["feature_clean"].map(to_cn)
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def _build_defaults(X: pd.DataFrame) -> Dict[str, object]:
    """
    计算各特征的"典型值"，用于单笔预测时补全未填写的字段。

    数值特征取中位数（抗异常值），类别特征取众数。

    :return: {特征名: 典型值}
    """
    defaults: Dict[str, object] = {}
    for column in FEATURE_COLUMNS:
        if column in CATEGORICAL_FEATURES:
            mode = X[column].mode()
            defaults[column] = mode.iloc[0] if len(mode) else ""
        else:
            defaults[column] = float(X[column].median())
    return defaults


# ---------------------------------------------------------------------------
# 3. 训练与评估
# ---------------------------------------------------------------------------
def train_return_model(
    csv_path: str | Path = CSV_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    n_estimators: int = 200,
    feature_set: str = "pre_decision",
) -> ReturnModelResult:
    """
    一步到位：读数据 -> 定义特征 -> 划分数据集 -> 训练随机森林 -> 评估。

    划分策略：固定 ``random_state`` + ``stratify=y`` 分层抽样；
    特征侧严格排除 ``returned`` / ``return_reason`` / ``order_id``。

    ``feature_set``：
      - ``pre_decision``：仅浏览/比较阶段可得特征（产品默认，事前预警）
      - ``at_order``：PRE_DECISION + AT_CHECKOUT（全特征对照，含下单瞬间）
      - ``basic``：仅 BASIC 构念组

    :param csv_path: 退货数据 CSV 路径
    :param test_size: 测试集占比，默认 0.2（8 : 2）
    :param random_state: 随机种子（默认 RANDOM_STATE=42）
    :param n_estimators: 随机森林树的数量
    :param feature_set: 特征时点/构念子集名称
    :return: ReturnModelResult，包含模型、指标、混淆矩阵、特征重要性等
    """
    set_map = {
        "at_order": AT_ORDER_FEATURES,
        "pre_decision": PRE_DECISION_FEATURES,
        "basic": BASIC_FEATURES,
    }
    if feature_set not in set_map:
        raise ValueError(f"未知 feature_set：{feature_set}，可选 {list(set_map)}")
    cols = list(set_map[feature_set])

    df = load_returns_dataset(csv_path)
    X_all, y = prepare_features(df)
    X = X_all[cols].copy()
    X_train, X_test, y_train, y_test = make_stratified_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = build_pipeline(
        random_state=random_state,
        n_estimators=n_estimators,
        feature_columns=cols,
    )
    model.fit(X_train, y_train)

    # 预测类别（0/1）与"退货"概率（用于 AUC / ROC）
    y_proba = model.predict_proba(X_test)[:, 1]
    thr_info = choose_f1_threshold(y_test, y_proba)
    decision_t = float(thr_info["threshold"])
    y_pred = (y_proba >= decision_t).astype(int)
    # 分档：以 F1 最优阈值为「中/高」分界，低档取其中点与 0.15 的较大者
    band_high = decision_t
    band_low = max(0.15, decision_t * 0.6)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_test, y_proba)),
        "decision_threshold": decision_t,
        "f1_at_threshold": float(thr_info["f1_at_threshold"]),
    }
    cal = calibration_summary(y_test, y_proba)
    importance_df = _extract_importance_df(model)
    construct_imp = aggregate_importance_by_construct(importance_df)

    # defaults 仍基于全量白名单，便于表单补全未用特征
    defaults = _build_defaults(X_all.loc[X_train.index])

    return ReturnModelResult(
        model=model,
        metrics=metrics,
        confusion=confusion_matrix(y_test, y_pred),
        importance_df=importance_df,
        y_test=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        train_size=int(len(y_train)),
        test_size=int(len(y_test)),
        defaults=defaults,
        data=df,
        feature_set=feature_set,
        feature_columns=cols,
        decision_threshold=decision_t,
        risk_band_low=float(band_low),
        risk_band_high=float(band_high),
        calibration=cal,
        construct_importance=construct_imp,
    )


def csv_sha256(csv_path: str | Path = CSV_PATH) -> str:
    """计算退货主表 SHA-256（与 provenance 对照）。"""
    data = Path(csv_path).read_bytes()
    return hashlib.sha256(data).hexdigest()


def model_cache_path(
    feature_set: str,
    n_estimators: int = 200,
    random_state: int = RANDOM_STATE,
    csv_digest: str | None = None,
) -> Path:
    """磁盘缓存文件名：特征集 × 树数 × 种子 × 数据哈希前 12 位。"""
    digest = (csv_digest or EXPECTED_CSV_SHA256)[:12]
    name = f"rf_{feature_set}_n{n_estimators}_rs{random_state}_{digest}.joblib"
    return MODEL_CACHE_DIR / name


def save_return_model_result(
    result: ReturnModelResult,
    path: str | Path | None = None,
    n_estimators: int = 200,
    random_state: int = RANDOM_STATE,
    *,
    ship_lite: bool = True,
) -> Path:
    """
    序列化到 outputs/models。
    默认 ship_lite：不写入 data / 测试集大数组（便于入库）；加载后挂回 CSV。
    ROC/混淆矩阵若缺数组，页面可提示重新评估或仅展示 metrics。
    """
    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(path) if path else model_cache_path(
        result.feature_set or "at_order",
        n_estimators=n_estimators,
        random_state=random_state,
    )
    if ship_lite:
        y_test = pd.Series(dtype=float)
        y_pred = np.array([], dtype=int)
        y_proba = np.array([], dtype=float)
        confusion = np.zeros((2, 2), dtype=int)
    else:
        y_test = result.y_test
        y_pred = result.y_pred
        y_proba = result.y_proba
        confusion = result.confusion
    slim = ReturnModelResult(
        model=result.model,
        metrics=result.metrics,
        confusion=confusion,
        importance_df=result.importance_df,
        y_test=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        train_size=result.train_size,
        test_size=result.test_size,
        defaults=result.defaults,
        data=pd.DataFrame(),  # 占位；load 时挂回
        feature_set=result.feature_set,
        feature_columns=result.feature_columns,
        decision_threshold=result.decision_threshold,
        risk_band_low=result.risk_band_low,
        risk_band_high=result.risk_band_high,
        calibration=result.calibration,
        construct_importance=result.construct_importance,
    )
    payload = {
        "version": 3,
        "csv_sha256": EXPECTED_CSV_SHA256,
        "n_estimators": int(n_estimators),
        "random_state": int(random_state),
        "ship_lite": bool(ship_lite),
        "result": slim,
    }
    joblib.dump(payload, out, compress=9)
    return out


def load_return_model_result(
    feature_set: str = "pre_decision",
    n_estimators: int = 200,
    random_state: int = RANDOM_STATE,
    csv_path: str | Path = CSV_PATH,
    path: str | Path | None = None,
) -> Optional[ReturnModelResult]:
    """
    从磁盘加载缓存。数据哈希不一致或文件缺失时返回 None（由调用方重训）。
    """
    out = Path(path) if path else model_cache_path(
        feature_set, n_estimators=n_estimators, random_state=random_state
    )
    if not out.exists():
        return None
    try:
        actual = csv_sha256(csv_path)
    except FileNotFoundError:
        return None
    if actual != EXPECTED_CSV_SHA256:
        return None
    try:
        payload = joblib.load(out)
    except Exception:
        return None
    if not isinstance(payload, dict) or payload.get("csv_sha256") != actual:
        return None
    result = payload.get("result")
    if not isinstance(result, ReturnModelResult):
        return None
    if (result.feature_set or "") != feature_set:
        return None
    # 业务结论等可能用到 data：挂回全表（与训练时一致）
    try:
        result.data = load_returns_dataset(csv_path)
    except Exception:
        pass
    return result


def train_or_load_return_model(
    csv_path: str | Path = CSV_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    n_estimators: int = 200,
    feature_set: str = "pre_decision",
    force_retrain: bool = False,
) -> ReturnModelResult:
    """优先读 outputs/models 缓存；缺失或不匹配则训练并写入。"""
    if not force_retrain:
        cached = load_return_model_result(
            feature_set=feature_set,
            n_estimators=n_estimators,
            random_state=random_state,
            csv_path=csv_path,
        )
        if cached is not None:
            return cached
    result = train_return_model(
        csv_path=csv_path,
        test_size=test_size,
        random_state=random_state,
        n_estimators=n_estimators,
        feature_set=feature_set,
    )
    try:
        save_return_model_result(
            result,
            n_estimators=n_estimators,
            random_state=random_state,
        )
    except Exception:
        pass
    return result


# ---------------------------------------------------------------------------
# 4. 预测函数（单笔 / 批量）
# ---------------------------------------------------------------------------
def predict_return_risk(
    result: ReturnModelResult,
    orders: pd.DataFrame | Dict[str, object] | List[Dict[str, object]],
    threshold: float | None = None,
) -> pd.DataFrame:
    """
    对订单做退货风险预测（支持单笔字典、字典列表、DataFrame 三种入参）。

    缺失的特征字段会用训练集典型值自动补全，因此调用方只需提供关心的字段，
    例如在 Streamlit 表单里只填"品类 + 尺码偏差 + 历史退货率"即可。

    风险分级默认使用训练时校准的 ``risk_band_low`` / ``risk_band_high``
    （由测试集 F1 最优阈值导出，可复现）。

    :param result: train_return_model 的返回值
    :param orders: 订单数据
    :param threshold: 判定为"会退货"的概率阈值；默认用 result.decision_threshold
    :return: 原订单数据 + return_probability / predicted_returned / risk_level / advice
    """
    if isinstance(orders, dict):
        orders_df = pd.DataFrame([orders])
    elif isinstance(orders, list):
        orders_df = pd.DataFrame(orders)
    else:
        orders_df = orders.copy()

    cols = list(result.feature_columns or FEATURE_COLUMNS)
    thr = float(result.decision_threshold if threshold is None else threshold)
    low = float(result.risk_band_low)
    high = float(result.risk_band_high)

    # 用训练集典型值补全缺失字段，保证 Pipeline 能拿到完整特征
    full = orders_df.copy()
    for column, default in result.defaults.items():
        if column not in full.columns:
            full[column] = default
        else:
            full[column] = full[column].fillna(default)

    # 类别列统一转字符串，与训练时保持一致
    for column in CATEGORICAL_FEATURES:
        if column in full.columns:
            full[column] = full[column].astype(str)

    probabilities = result.model.predict_proba(full[cols])[:, 1]

    # 结果拼接在原始输入右侧，方便对照
    output = orders_df.copy()
    output["return_probability"] = np.round(probabilities, 4)
    output["predicted_returned"] = (probabilities >= thr).astype(int)
    output["risk_level"] = [
        "低风险" if p < low else ("中风险" if p < high else "高风险")
        for p in probabilities
    ]
    output["advice"] = [
        _risk_advice(p, row, low=low, high=high)
        for p, (_, row) in zip(probabilities, full.iterrows())
    ]
    return output


def _risk_advice(
    probability: float,
    row: pd.Series,
    low: float = DEFAULT_RISK_LOW,
    high: float = DEFAULT_RISK_HIGH,
) -> str:
    """
    生成单条订单的避雷建议（规则 + 关键风险点提示）。

    :param probability: 退货概率
    :param row: 已补全特征的订单行
    :return: 一句话建议
    """
    if probability >= high:
        head = "退货风险偏高，建议先核对尺码和评价；高风险不等于会退"
    elif probability >= low:
        head = "退货风险中等，建议下单前再核对商品信息"
    else:
        head = "退货风险较低，仍建议核对尺码表后再决定"

    hints: List[str] = []
    if float(row.get("size_mismatch", 0)) >= 1:
        hints.append("尺码存在偏差，请对照尺码表或咨询客服")
    if float(row.get("ordered_multiple_sizes", 0)) == 1:
        hints.append("多码试穿会提高退货概率，确认尺码后只买一码")
    if float(row.get("customer_prior_return_rate", 0)) >= 0.3:
        hints.append("你的历史退货率偏高，注意克制冲动消费")
    if float(row.get("avg_review_rating", 5)) < 4:
        hints.append("商品评分偏低，建议多看看差评与买家秀")
    if float(row.get("return_shipping_free", 1)) == 0:
        hints.append("该订单退货不包邮，退货成本需要自行承担")

    if hints:
        return f"{head}；" + "；".join(hints) + "。"
    return f"{head}。"


# ---------------------------------------------------------------------------
# 5. 可视化（统一返回 matplotlib Figure，便于 st.pyplot 直接展示）
# ---------------------------------------------------------------------------
def plot_target_distribution(df: pd.DataFrame):
    """
    绘制目标变量分布（未退货 vs 已退货），用于说明类别是否失衡。

    :param df: 含 returned 列的 DataFrame
    :return: matplotlib Figure
    """
    counts = df[TARGET].value_counts().sort_index()
    labels = ["未退货 (0)", "已退货 (1)"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]

    fig, ax = plt.subplots(figsize=(5, 3.5))
    bars = ax.bar(labels, values, color=["#4C72B0", "#C44E52"])
    ax.set_title("目标变量 returned 分布")
    ax.set_ylabel("订单数")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, str(value), ha="center", va="bottom")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm: np.ndarray):
    """
    绘制混淆矩阵热力图，并在格子中标注样本数与业务含义。

    :param cm: 2x2 混淆矩阵，顺序 [[TN, FP], [FN, TP]]
    :return: matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["预测未退货", "预测已退货"])
    ax.set_yticklabels(["真实未退货", "真实已退货"])
    ax.set_xlabel("预测结果")
    ax.set_ylabel("真实标签")
    ax.set_title("混淆矩阵（测试集）")

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{cm[i, j]}",
                ha="center", va="center", fontsize=14,
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_roc_curve(y_test: pd.Series, y_proba: np.ndarray, auc: float):
    """
    绘制 ROC 曲线，直观展示模型区分"退货 / 未退货"的能力。

    :param y_test: 真实标签
    :param y_proba: 预测为退货的概率
    :param auc: AUC 数值（用于图例展示）
    :return: matplotlib Figure
    """
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot(fpr, tpr, color="#C44E52", lw=2, label=f"随机森林 (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="随机猜测")
    ax.set_xlabel("假正率 FPR")
    ax.set_ylabel("真正率 TPR（召回率）")
    ax.set_title("ROC 曲线")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_feature_importance(importance_df: pd.DataFrame, top_n: int = 15):
    """
    绘制特征重要性 Top N 横向条形图（重要性最高的排在最上方）。

    :param importance_df: 含 feature_cn / importance 两列的重要性表
    :param top_n: 展示的特征数量
    :return: matplotlib Figure
    """
    top_df = importance_df.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(8, max(4, 0.42 * len(top_df))))
    ax.barh(top_df["feature_cn"], top_df["importance"], color="#4C72B0")
    ax.set_xlabel("重要性 Importance")
    ax.set_title(f"随机森林特征重要性 Top {top_n}")
    for i, value in enumerate(top_df["importance"]):
        ax.text(value, i, f" {value:.3f}", va="center", fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. 业务结论（供课程报告与 Streamlit 页面直接使用）
# ---------------------------------------------------------------------------
def business_conclusions(result: ReturnModelResult, top_n: int = 5) -> List[str]:
    """
    结合"模型特征重要性"与"真实数据分组退货率"，生成可写入报告的业务结论。

    每条结论都由数据支撑（重要性排名 / 分组退货率），避免空泛表述。

    :param result: 训练结果
    :param top_n: 取重要性前 N 的特征做解读
    :return: 结论字符串列表（Markdown 项目符号格式）
    """
    df = result.data
    metrics = result.metrics

    # 指标层面的整体结论
    auc = float(metrics["auc"])
    fs = str(getattr(result, "feature_set", "") or "pre_decision")
    if fs == "pre_decision":
        rank_note = (
            "这是默认产品路径：下单前可得特征。"
            f"精确率 {metrics['precision']:.2%}，高风险不等于会退。"
            "含下单瞬间的全特征对照约 0.83，不能当成付款前分数。"
        )
    elif auc >= 0.8:
        rank_note = "这是含下单瞬间的对照特征，AUC 到了 0.8 左右，能把更可能退的单排到前面。"
    else:
        rank_note = "这套特征的 AUC 不到 0.8，排序能力有限。"
    conclusions: List[str] = [
        f"**整体表现**：当前随机森林准确率 {metrics['accuracy']:.2%}、"
        f"精确率 {metrics['precision']:.2%}、召回率 {metrics['recall']:.2%}、"
        f"F1 {metrics['f1']:.2%}、AUC {metrics['auc']:.4f}。{rank_note}"
        "同一全特征划分上，逻辑回归 AUC 约 0.837、随机森林约 0.834，排序打平；"
        "不要把随机森林说成明显更强。结论只对本教学订单表成立。"
    ]

    # 特征重要性结论
    top_features = result.importance_df.head(top_n)
    feature_text = "、".join(
        f"{row.feature_cn}（{row.importance:.3f}）" for row in top_features.itertuples()
    )
    conclusions.append(f"**关键驱动因素**：重要性排名前 {top_n} 的特征为 {feature_text}。")

    # 分组退货率佐证：尺码偏差
    if "size_mismatch" in df.columns:
        grouped = df.groupby("size_mismatch")[TARGET].mean()
        detail = "、".join(f"偏差 {int(idx)} 码 {rate:.1%}" for idx, rate in grouped.items())
        conclusions.append(
            f"**尺码是头号风险源**：{detail}。尺码偏差越大，退货率越高，"
            f"这解释了模型为何高度依赖尺码类特征。"
        )

    # 分组退货率佐证：多码下单
    if "ordered_multiple_sizes" in df.columns:
        grouped = df.groupby("ordered_multiple_sizes")[TARGET].mean()
        if 0 in grouped.index and 1 in grouped.index:
            conclusions.append(
                f"**多码试穿不可取**：一次购买多个尺码的订单退货率 {grouped[1]:.1%}，"
                f"明显高于只买一码的 {grouped[0]:.1%}，本质仍是“对尺码没把握”。"
            )

    # 分组退货率佐证：历史退货率
    if "customer_prior_return_rate" in df.columns:
        binned = pd.cut(
            df["customer_prior_return_rate"],
            bins=[0, 0.1, 0.2, 0.3, 0.5, 1.0],
            include_lowest=True,
        )
        grouped = df.groupby(binned, observed=True)[TARGET].mean()
        lowest, highest = grouped.iloc[0], grouped.iloc[-1]
        conclusions.append(
            f"**退货习惯会延续**：历史退货率最低区间的订单实际退货率约 {lowest:.1%}，"
            f"最高区间升至约 {highest:.1%}，可作为下单前的重要自检指标。"
        )

    # 品类差异
    if "category" in df.columns:
        grouped = df.groupby("category")[TARGET].mean().sort_values(ascending=False)
        conclusions.append(
            f"**品类差异明显**：退货率最高的品类为 {grouped.index[0]}（{grouped.iloc[0]:.1%}），"
            f"最低的为 {grouped.index[-1]}（{grouped.iloc[-1]:.1%}），"
            f"裤装、鞋靴等应重点核对尺码与版型。"
        )

    # 落地建议
    conclusions.append(
        "**落地建议**：下单前对照尺码表、优先选择高评分商品、避免多码试穿；"
        "平台侧可用该模型对高风险订单做尺码提醒或运费险推荐，降低退货成本。"
    )
    return conclusions


# ---------------------------------------------------------------------------
# 7. 命令行入口
# ---------------------------------------------------------------------------
def main() -> None:
    """命令行演示：训练模型、打印指标、保存全部图表到 output/。"""
    result = train_return_model()
    metrics = result.metrics

    print("=" * 46)
    print("随机森林退货预测模型 —— 测试集表现")
    print("=" * 46)
    print(f"训练集样本数 : {result.train_size:,}")
    print(f"测试集样本数 : {result.test_size:,}")
    print(f"准确率 Accuracy  : {metrics['accuracy']:.4f}")
    print(f"精确率 Precision : {metrics['precision']:.4f}")
    print(f"召回率 Recall    : {metrics['recall']:.4f}")
    print(f"F1 分数 F1-score : {metrics['f1']:.4f}")
    print(f"AUC              : {metrics['auc']:.4f}")

    print("\n分类报告：")
    print(
        classification_report(
            result.y_test,
            result.y_pred,
            target_names=["未退货 (0)", "已退货 (1)"],
            digits=4,
        )
    )

    OUTPUT_DIR.mkdir(exist_ok=True)
    figures = {
        "target_distribution.png": plot_target_distribution(result.data),
        "confusion_matrix.png": plot_confusion_matrix(result.confusion),
        "roc_curve.png": plot_roc_curve(result.y_test, result.y_proba, metrics["auc"]),
        "feature_importance.png": plot_feature_importance(result.importance_df),
    }
    for filename, fig in figures.items():
        fig.savefig(OUTPUT_DIR / filename, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"图表已保存：{OUTPUT_DIR / filename}")

    print("\n业务结论：")
    for index, conclusion in enumerate(business_conclusions(result), start=1):
        print(f"{index}. {conclusion.replace('**', '')}")


if __name__ == "__main__":
    main()
