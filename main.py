"""콘크리트 압축강도 예측 Gradio 앱.

CSV 파일(원본 입력 8개 컬럼)을 업로드하면 models/ 폴더의 학습된 모델로
콘크리트 압축강도를 예측해 화면에 표로 보여준다.
"""

import pandas as pd
import gradio as gr

from ml_predict import predict_from_raw, load_model, FEATURE_COLUMNS

_model = load_model()

PREDICTION_COL = "predicted_concrete_compressive_strength"

TABLE_CSS = """
<style>
.prediction-table { border-collapse: collapse; width: 100%; }
.prediction-table th, .prediction-table td {
    border: 1px solid #ddd; padding: 6px 10px; text-align: right;
}
.prediction-table th { background: #f5f5f5; }
.prediction-table td.predicted { color: red; font-weight: bold; }
</style>
"""


def render_result_table(result_df: pd.DataFrame) -> str:
    result_df = result_df.round(3)
    headers = "".join(f"<th>{col}</th>" for col in result_df.columns)
    rows = []
    for _, row in result_df.iterrows():
        cells = "".join(
            f'<td class="predicted">{row[col]}</td>'
            if col == PREDICTION_COL
            else f"<td>{row[col]}</td>"
            for col in result_df.columns
        )
        rows.append(f"<tr>{cells}</tr>")
    return (
        TABLE_CSS
        + f'<table class="prediction-table"><thead><tr>{headers}</tr></thead>'
        + f"<tbody>{''.join(rows)}</tbody></table>"
    )


def predict_csv(file_path: str):
    if file_path is None:
        return None, "CSV 파일을 업로드하세요."

    try:
        raw_df = pd.read_csv(file_path)
        result_df = predict_from_raw(raw_df, model=_model)
    except Exception as e:
        return None, f"예측 중 오류가 발생했습니다: {e}"

    status = f"예측 완료: {len(result_df)}행"
    return render_result_table(result_df), status


with gr.Blocks(title="콘크리트 압축강도 예측") as demo:
    gr.Markdown("# 콘크리트 압축강도 예측")
    gr.Markdown(
        "다음 8개 컬럼을 포함한 CSV 파일을 업로드하세요: "
        + ", ".join(FEATURE_COLUMNS)
    )

    file_input = gr.File(label="CSV 업로드", file_types=[".csv"], type="filepath")
    predict_button = gr.Button("예측 실행", variant="primary")

    status_output = gr.Markdown()
    result_output = gr.HTML(label="예측 결과")

    predict_button.click(
        fn=predict_csv,
        inputs=file_input,
        outputs=[result_output, status_output],
    )
    file_input.change(
        fn=predict_csv,
        inputs=file_input,
        outputs=[result_output, status_output],
    )


if __name__ == "__main__":
    demo.launch()
