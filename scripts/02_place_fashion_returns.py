"""
将 fashion_returns_master.csv 放到项目根目录，并校验列名是否覆盖建模所需字段。

来源优先级：
1. 本机已解压的 Kaggle 风格 archive（Downloads/archive/）
2. Downloads/archive.zip
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = ROOT / "fashion_returns_master.csv"
OUT_DICT = ROOT / "data_dictionary.csv"
PROVENANCE = ROOT / "outputs" / "tables" / "fashion_returns_provenance.md"

SRC_DIR = Path(r"C:\Users\23222\Downloads\archive")
SRC_ZIP = Path(r"C:\Users\23222\Downloads\archive.zip")

REQUIRED_FEATURES = [
    "marketplace_region",
    "category",
    "fabric",
    "fit_type",
    "device",
    "price_usd",
    "discount_pct",
    "is_premium",
    "size_ordered",
    "size_usual",
    "size_mismatch",
    "ordered_multiple_sizes",
    "customer_prior_orders",
    "customer_prior_return_rate",
    "avg_review_rating",
    "num_reviews",
    "reviews_read",
    "size_chart_viewed",
    "model_shown",
    "is_gift",
    "days_to_delivery",
    "return_shipping_free",
]
REQUIRED_LABELS = ["return_reason", "returned"]
PREFERRED_EXTRA = ["order_id"]


def resolve_sources() -> tuple[Path, Path | None]:
    master = SRC_DIR / "fashion_returns_master.csv"
    dictionary = SRC_DIR / "data_dictionary.csv"
    if master.exists():
        return master, dictionary if dictionary.exists() else None

    if SRC_ZIP.exists():
        extract_to = ROOT / "data" / "raw" / "_kaggle_archive"
        extract_to.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(SRC_ZIP) as zf:
            zf.extractall(extract_to)
        master = extract_to / "fashion_returns_master.csv"
        dictionary = extract_to / "data_dictionary.csv"
        if not master.exists():
            raise FileNotFoundError(f"zip 中无 fashion_returns_master.csv: {SRC_ZIP}")
        return master, dictionary if dictionary.exists() else None

    raise FileNotFoundError(
        "未找到本地 fashion_returns_master.csv / archive.zip；"
        "且当前环境无 Kaggle API 凭证，无法在线重下。"
    )


def main() -> None:
    src_master, src_dict = resolve_sources()
    shutil.copy2(src_master, OUT_CSV)
    if src_dict is not None:
        shutil.copy2(src_dict, OUT_DICT)

    df = pd.read_csv(OUT_CSV)
    cols = list(df.columns)
    missing_feat = [c for c in REQUIRED_FEATURES if c not in cols]
    missing_lab = [c for c in REQUIRED_LABELS if c not in cols]
    extra = [c for c in cols if c not in REQUIRED_FEATURES + REQUIRED_LABELS]

    print("source_master:", src_master)
    print("dest:", OUT_CSV)
    print("shape:", df.shape)
    print("columns:", cols)
    print("missing_features:", missing_feat)
    print("missing_labels:", missing_lab)
    print("extra_columns:", extra)
    print("category unique:", sorted(df["category"].astype(str).unique().tolist()))
    print("return_reason unique:", sorted(df["return_reason"].astype(str).unique().tolist()))
    print("returned rate:", float(df["returned"].mean()))

    if missing_feat or missing_lab:
        raise SystemExit("列校验失败，未写入可用文件状态")

    # 列顺序：尽量与常见 master 一致；无重命名（源列已对齐）
    ordered = [c for c in PREFERRED_EXTRA + REQUIRED_FEATURES + REQUIRED_LABELS if c in cols]
    ordered += [c for c in cols if c not in ordered]
    df[ordered].to_csv(OUT_CSV, index=False)

    PROVENANCE.parent.mkdir(parents=True, exist_ok=True)
    PROVENANCE.write_text(
        "\n".join(
            [
                "# fashion_returns_master.csv 落地说明",
                "",
                "## 搜索结论（HuggingFace / Kaggle）",
                "",
                "- HuggingFace：`HfApi.list_datasets` 检索 `fashion returns` /"
                " `fashion_returns_master` / `return_reason fashion`，"
                "**未找到**与本项目 22 特征 + `return_reason` + `returned` 同构的公开数据集。",
                "- Kaggle：存在同主题 notebook"
                " [`sergionefedov/notebook6cc409dd39`](https://www.kaggle.com/code/sergionefedov/notebook6cc409dd39)"
                "（Fashion Returns Prediction，强调 size mismatch / category / fabric / region），"
                "但本机 **无** `~/.kaggle/kaggle.json`，无法 API 重下；"
                "公开检索也未稳定解析到可匿名下载的 dataset slug。",
                "- 其它 Kaggle 退货集（ReturnIQ、India ecommerce returns、Apparel BI 等）"
                "列名与代码硬编码 schema **不一致**，硬映射会引入大量虚构字段，已排除。",
                "",
                "## 实际采用来源",
                "",
                f"- 本地 Kaggle 风格压缩包：`{SRC_ZIP}`"
                "（内含 `fashion_returns_master.csv` + `data_dictionary.csv`）",
                f"- 已解压副本：`{src_master}`",
                f"- 复制到项目根：`{OUT_CSV}`",
                f"- 字段字典：`{OUT_DICT if src_dict else '（无）'}`",
                "",
                "## 列校验",
                "",
                f"- shape: `{df.shape[0]}` × `{df.shape[1]}`",
                f"- 所需 22 特征全部存在：`{missing_feat == []}`",
                f"- `return_reason` / `returned` 存在：`{missing_lab == []}`",
                f"- 额外列：`{extra}`（含 `order_id`，建模时会剔除）",
                "- **无需列名重映射**：源文件列名已与 `return_model.FEATURE_COLUMNS` 对齐。",
                "",
                "## category / return_reason",
                "",
                f"- category: `{sorted(df['category'].astype(str).unique().tolist())}`",
                f"- return_reason: `{sorted(df['return_reason'].astype(str).unique().tolist())}`",
                f"- returned mean: `{float(df['returned'].mean()):.4f}`",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print("wrote", PROVENANCE)


if __name__ == "__main__":
    main()
