import gradio as gr
import cv2
import tempfile
import time
from ultralytics import YOLOv10

def yolov10_inference(image, video, model_id, image_size, conf_threshold):
    # Memuat model
    model = YOLOv10.from_pretrained(f'jameslahm/{model_id}')
    
    if image:
        results = model.predict(source=image, imgsz=image_size, conf=conf_threshold)
        annotated_image = results[0].plot()
        return annotated_image[:, :, ::-1], None
    else:
        video_path = tempfile.mktemp(suffix=".webm")
        with open(video_path, "wb") as f:
            with open(video, "rb") as g:
                f.write(g.read())

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        output_video_path = tempfile.mktemp(suffix=".webm")
        out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'vp80'), fps, (frame_width, frame_height))

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # --- STRATEGI RoI (Region of Interest) ---
            # Kita mengambil area tengah (misal 70% dari frame) untuk simulasi optimasi
            roi_h, roi_w = int(frame_height * 0.7), int(frame_width * 0.7)
            y1, x1 = (frame_height - roi_h) // 2, (frame_width - roi_w) // 2
            roi_frame = frame[y1:y1+roi_h, x1:x1+roi_w]

            # Inferensi hanya pada RoI (Lebih ringan & cepat)
            start_time = time.time()
            results = model.predict(source=roi_frame, imgsz=image_size, conf=conf_threshold, verbose=False)
            end_time = time.time()
            
            # Hitung Latency untuk data penelitian
            latency = (end_time - start_time) * 1000 
            
            # Gambar hasil kembali ke frame asli
            annotated_roi = results[0].plot()
            frame[y1:y1+roi_h, x1:x1+roi_w] = annotated_roi
            
            # Tambahkan visualisasi kotak RoI dan Latency (AR-Style Overlay)
            cv2.rectangle(frame, (x1, y1), (x1+roi_w, y1+roi_h), (255, 0, 0), 2)
            cv2.putText(frame, f"RoI Optimized | Latency: {latency:.2f}ms", (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

            out.write(frame)

        cap.release()
        out.release()

        return None, output_video_path

# Fungsi sisa (yolov10_inference_for_examples, app, dll) tetap sama
def yolov10_inference_for_examples(image, model_path, image_size, conf_threshold):
    annotated_image, _ = yolov10_inference(image, None, model_path, image_size, conf_threshold)
    return annotated_image

def app():
    with gr.Blocks():
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Image", visible=True)
                video = gr.Video(label="Video", visible=False)
                input_type = gr.Radio(
                    choices=["Image", "Video"],
                    value="Image",
                    label="Input Type",
                )
                model_id = gr.Dropdown(
                    label="Model (YOLOv10 NMS-Free)",
                    choices=["yolov10n", "yolov10s", "yolov10m", "yolov10b", "yolov10l", "yolov10x"],
                    value="yolov10n", # Default ke Nano untuk kecepatan
                )
                image_size = gr.Slider(
                    label="Image Size",
                    minimum=320,
                    maximum=1280,
                    step=32,
                    value=640,
                )
                conf_threshold = gr.Slider(
                    label="Confidence Threshold",
                    minimum=0.0,
                    maximum=1.0,
                    step=0.05,
                    value=0.25,
                )
                yolov10_infer = gr.Button(value="Detect Objects (with RoI)")

            with gr.Column():
                output_image = gr.Image(type="numpy", label="Annotated Image", visible=True)
                output_video = gr.Video(label="Annotated Video", visible=False)

        def update_visibility(input_type):
            image = gr.update(visible=True) if input_type == "Image" else gr.update(visible=False)
            video = gr.update(visible=False) if input_type == "Image" else gr.update(visible=True)
            output_image = gr.update(visible=True) if input_type == "Image" else gr.update(visible=False)
            output_video = gr.update(visible=False) if input_type == "Image" else gr.update(visible=True)
            return image, video, output_image, output_video

        input_type.change(
            fn=update_visibility,
            inputs=[input_type],
            outputs=[image, video, output_image, output_video],
        )

        def run_inference(image, video, model_id, image_size, conf_threshold, input_type):
            if input_type == "Image":
                return yolov10_inference(image, None, model_id, image_size, conf_threshold)
            else:
                return yolov10_inference(None, video, model_id, image_size, conf_threshold)

        yolov10_infer.click(
            fn=run_inference,
            inputs=[image, video, model_id, image_size, conf_threshold, input_type],
            outputs=[output_image, output_video],
        )

gradio_app = gr.Blocks()
with gradio_app:
    gr.HTML("<h1 style='text-align: center'>YOLOv10: Hybrid Edge-Assisted (RoI Mode)</h1>")
    with gr.Row():
        with gr.Column():
            app()

if __name__ == '__main__':
    gradio_app.launch()