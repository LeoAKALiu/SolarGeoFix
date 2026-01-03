"""Streamlit UI for Solar Pile Counting & Construction Monitoring System."""

import io
from pathlib import Path
from typing import Optional

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

from src.models.detection import Detection, DetectionStatus
from src.processing.geometric_corrector import GeometricCorrector
from src.utils.io import load_detections_from_csv, load_detections_from_json

# Page configuration
st.set_page_config(
    page_title="太阳能桩计数系统",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern, healing color style
st.markdown(
    """
    <style>
    /* 全局样式 */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #e8ecf0 100%);
        padding: 2rem;
    }
    
    /* 主容器 */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* 标题样式 */
    h1 {
        color: #1a202c;
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 1rem;
        letter-spacing: -0.02em;
    }
    
    h2 {
        color: #2d3748;
        font-size: 1.5rem;
        font-weight: 600;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    
    h3 {
        color: #4a5568;
        font-size: 1.2rem;
        font-weight: 600;
        margin-top: 1rem;
        margin-bottom: 0.75rem;
    }
    
    /* 按钮样式 */
    .stButton>button {
        background: linear-gradient(135deg, #6bcf7f 0%, #5bb86f 100%);
        color: white;
        border-radius: 12px;
        border: none;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        font-size: 0.95rem;
        transition: all 0.3s ease;
        box-shadow: 0 2px 8px rgba(107, 207, 127, 0.3);
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, #5bb86f 0%, #4aa85e 100%);
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(107, 207, 127, 0.4);
    }
    
    /* 侧边栏样式 */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffffff 0%, #f8f9fa 100%);
        border-right: 1px solid #e2e8f0;
    }
    
    /* 滑块样式 */
    .stSlider {
        margin: 1rem 0;
    }
    
    /* 复选框样式 */
    .stCheckbox {
        margin: 0.5rem 0;
    }
    
    /* 指标卡片样式 */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        color: #1a202c;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 0.95rem;
        font-weight: 500;
        color: #4a5568;
    }
    
    /* 文件上传样式 */
    .stFileUploader {
        background: white;
        border-radius: 12px;
        padding: 1rem;
        border: 2px dashed #cbd5e0;
        transition: all 0.3s ease;
    }
    
    .stFileUploader:hover {
        border-color: #6bcf7f;
        background: #f7fafc;
    }
    
    /* 信息框样式 */
    .stInfo {
        background: linear-gradient(135deg, #e6fffa 0%, #b2f5ea 100%);
        border-left: 4px solid #38b2ac;
        border-radius: 8px;
        padding: 1rem;
    }
    
    /* 错误框样式 */
    .stAlert {
        border-radius: 8px;
    }
    
    /* 分隔线 */
    hr {
        margin: 1.5rem 0;
        border: none;
        border-top: 1px solid #e2e8f0;
    }
    
    /* 代码块样式 */
    .stCodeBlock {
        border-radius: 8px;
    }
    
    /* 表格样式 */
    .stDataFrame {
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def visualize_detections(
    image: Image.Image,
    detections: list[Detection],
    show_original: bool = True,
    show_recovered: bool = True,
    show_rejected: bool = True,
) -> plt.Figure:
    """Visualize detections on the image.

    Args:
        image: PIL Image to draw on
        detections: List of detections to visualize
        show_original: Whether to show original valid detections
        show_recovered: Whether to show recovered detections
        show_rejected: Whether to show rejected detections

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    ax.imshow(image)
    ax.set_xlabel("X (像素)", fontsize=11, color="#4a5568")
    ax.set_ylabel("Y (像素)", fontsize=11, color="#4a5568")
    ax.set_title("太阳能桩检测结果", fontsize=16, fontweight="bold", color="#1a202c", pad=20)

    # Plot detections by status
    for det in detections:
        x = det.x_center
        y = det.y_center
        w = det.width
        h = det.height

        # Calculate bounding box corners
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2

        if det.status == DetectionStatus.VALID and show_original:
            # Green box for valid detections
            rect = mpatches.Rectangle(
                (x1, y1), w, h, linewidth=2, edgecolor="green", facecolor="none"
            )
            ax.add_patch(rect)
            ax.plot(x, y, "go", markersize=4)

        elif det.status == DetectionStatus.RECOVERED and show_recovered:
            # Yellow dashed box for recovered
            rect = mpatches.Rectangle(
                (x1, y1),
                w,
                h,
                linewidth=2,
                edgecolor="orange",
                facecolor="none",
                linestyle="--",
            )
            ax.add_patch(rect)
            ax.plot(x, y, "yo", markersize=5, markerfacecolor="yellow", markeredgecolor="orange")

        elif det.status == DetectionStatus.REJECTED and show_rejected:
            # Red X for rejected
            ax.plot(x, y, "rx", markersize=10, markeredgewidth=2)

    # Add legend
    legend_elements = []
    if show_original:
        legend_elements.append(mpatches.Patch(color="green", label="有效检测（原始）"))
    if show_recovered:
        legend_elements.append(mpatches.Patch(color="orange", linestyle="--", label="恢复的桩"))
    if show_rejected:
        legend_elements.append(
            mpatches.Patch(color="red", marker="x", label="拒绝的异常值")
        )

    if legend_elements:
        ax.legend(handles=legend_elements, loc="upper right", fontsize=10)

    plt.tight_layout()
    return fig


def get_statistics(detections: list[Detection]) -> dict[str, int]:
    """Calculate detection statistics.

    Args:
        detections: List of detections

    Returns:
        Dictionary with statistics
    """
    total = len([d for d in detections if d.status != DetectionStatus.REJECTED])
    original = len([d for d in detections if d.status == DetectionStatus.VALID])
    recovered = len([d for d in detections if d.status == DetectionStatus.RECOVERED])
    rejected = len([d for d in detections if d.status == DetectionStatus.REJECTED])

    return {
        "total": total,
        "original": original,
        "recovered": recovered,
        "rejected": rejected,
    }


def main() -> None:
    """主 Streamlit 应用程序。"""
    st.title("太阳能桩计数与施工监控系统")
    st.markdown("---")

    # Sidebar for file uploads and parameters
    with st.sidebar:
        st.header("输入文件")
        image_file = st.file_uploader(
            "上传正射影像图片", type=["png", "jpg", "jpeg"], key="image"
        )
        detection_file = st.file_uploader(
            "上传检测结果文件（JSON 或 CSV）", type=["json", "csv"], key="detections"
        )

        st.markdown("---")
        st.header("几何校正参数")

        enable_correction = st.checkbox("启用几何校正", value=True)

        if enable_correction:
            st.subheader("RANSAC 参数")
            ransac_residual_threshold = st.slider(
                "残差阈值（像素）",
                min_value=1.0,
                max_value=20.0,
                value=5.0,
                step=0.5,
                help="点被考虑为内点的最大距离",
            )
            ransac_max_trials = st.slider(
                "最大 RANSAC 迭代次数",
                min_value=100,
                max_value=5000,
                value=1000,
                step=100,
                help="RANSAC 算法的最大迭代次数",
            )
            min_row_points = st.slider(
                "每行最少点数",
                min_value=2,
                max_value=10,
                value=3,
                step=1,
                help="形成有效行所需的最少点数",
            )

            st.subheader("间隙检测")
            gap_tolerance = st.slider(
                "间隙容差",
                min_value=0.1,
                max_value=1.0,
                value=0.3,
                step=0.05,
                help="间隙检测的容差（相对于中位数间距的分数）",
            )

            st.subheader("异常值过滤")
            outlier_distance_threshold = st.slider(
                "异常值距离阈值（像素）",
                min_value=1.0,
                max_value=50.0,
                value=10.0,
                step=1.0,
                help="保留检测结果的最大行距离",
            )
            min_confidence_for_keep = st.slider(
                "保留异常值的最小置信度",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.05,
                help="保留异常值检测结果的最小置信度",
            )

    # Main content area
    col1, col2 = st.columns([2, 1])

    with col1:
        st.header("可视化结果")
        if image_file is not None and detection_file is not None:
            # Load image
            image = Image.open(image_file)
            image_array = np.array(image)

            # Load detections
            try:
                file_extension = Path(detection_file.name).suffix.lower()
                detection_file.seek(0)  # Reset file pointer before reading
                if file_extension == ".json":
                    detections = load_detections_from_json(io.BytesIO(detection_file.read()))
                elif file_extension == ".csv":
                    detection_file.seek(0)  # Reset again for CSV
                    detections = load_detections_from_csv(io.BytesIO(detection_file.read()))
                else:
                    st.error(f"不支持的文件格式: {file_extension}")
                    return

                # Apply geometric correction if enabled
                if enable_correction:
                    corrector = GeometricCorrector(
                        ransac_residual_threshold=ransac_residual_threshold,
                        ransac_max_trials=ransac_max_trials,
                        min_row_points=min_row_points,
                        gap_tolerance=gap_tolerance,
                        outlier_distance_threshold=outlier_distance_threshold,
                        min_confidence_for_keep=min_confidence_for_keep,
                    )
                    corrected_detections = corrector.correct(detections)
                else:
                    corrected_detections = detections

                # Display options
                st.subheader("显示选项")
                col_opt1, col_opt2, col_opt3 = st.columns(3)
                with col_opt1:
                    show_original = st.checkbox("显示原始检测", value=True)
                with col_opt2:
                    show_recovered = st.checkbox("显示恢复的桩", value=True)
                with col_opt3:
                    show_rejected = st.checkbox("显示拒绝的异常值", value=True)

                # Visualize
                fig = visualize_detections(
                    image, corrected_detections, show_original, show_recovered, show_rejected
                )
                st.pyplot(fig)

            except Exception as e:
                st.error(f"处理文件时出错: {str(e)}")
                st.exception(e)
        else:
            st.info("请上传图片和检测结果文件以开始使用")

    with col2:
        st.header("统计信息")
        if image_file is not None and detection_file is not None:
            try:
                file_extension = Path(detection_file.name).suffix.lower()
                if file_extension == ".json":
                    detection_file.seek(0)
                    detections = load_detections_from_json(io.BytesIO(detection_file.read()))
                elif file_extension == ".csv":
                    detection_file.seek(0)
                    detections = load_detections_from_csv(io.BytesIO(detection_file.read()))
                else:
                    st.stop()

                if enable_correction:
                    corrector = GeometricCorrector(
                        ransac_residual_threshold=ransac_residual_threshold,
                        ransac_max_trials=ransac_max_trials,
                        min_row_points=min_row_points,
                        gap_tolerance=gap_tolerance,
                        outlier_distance_threshold=outlier_distance_threshold,
                        min_confidence_for_keep=min_confidence_for_keep,
                    )
                    corrected_detections = corrector.correct(detections)
                else:
                    corrected_detections = detections

                stats = get_statistics(corrected_detections)

                st.metric("总桩数", stats["total"], delta=None)
                st.metric("原始检测数", stats["original"], delta=None)
                st.metric(
                    "恢复的桩数",
                    stats["recovered"],
                    delta=f"+{stats['recovered']}" if stats["recovered"] > 0 else None,
                )
                st.metric(
                    "拒绝的异常值",
                    stats["rejected"],
                    delta=f"-{stats['rejected']}" if stats["rejected"] > 0 else None,
                )

                # Additional info
                st.markdown("---")
                st.subheader("详细信息")
                st.write(f"图片尺寸: {image.size[0]} × {image.size[1]} 像素")
                if enable_correction:
                    num_rows = len(set(d.row_id for d in corrected_detections if d.row_id is not None))
                    st.write(f"检测到的行数: {num_rows}")

            except Exception as e:
                st.error(f"计算统计信息时出错: {str(e)}")


if __name__ == "__main__":
    main()

