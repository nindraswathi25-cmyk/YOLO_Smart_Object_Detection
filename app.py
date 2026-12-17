
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import pandas as pd
import io
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="YOLO Smart Object Detection",
    page_icon="🎯",
    layout="wide"
)




st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #0E1117;
}

/* Main dashboard headings */
h1 {
    color: #FFFFFF !important;
    font-size: 36px !important;
    font-weight: 800 !important;
}

h2 {
    color: #38BDF8 !important;
    font-size: 28px !important;
    font-weight: 750 !important;
}

h3 {
    color: #67E8F9 !important;
    font-size: 23px !important;
    font-weight: 700 !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #1E293B;
    border: 1px solid #38BDF8;
    padding: 20px;
    border-radius: 12px;
}

/* Metric labels */
[data-testid="stMetricLabel"] {
    color: #E2E8F0 !important;
    font-size: 16px !important;
    font-weight: 600 !important;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #38BDF8 !important;
    font-size: 30px !important;
    font-weight: 800 !important;
}

/* General text */
.stMarkdown p {
    color: #E2E8F0;
}

/* Buttons */
.stButton > button {
    border-radius: 8px;
    font-weight: bold;
}

/* Sidebar headings */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #38BDF8 !important;
    font-weight: 700 !important;
}

</style>
""", unsafe_allow_html=True)


# Load YOLO model
@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")

model = load_model()

# Application title
st.title("🎯 YOLO Smart Object Detection")
st.write(
    "Upload an image and let YOLO detect objects "
    "using real-time object detection technology."
)

st.divider()

# Sidebar settings
st.sidebar.header("⚙️ Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.5,
    step=0.05
)

st.sidebar.info(
    "Higher confidence means fewer but more confident detections."
)


# Multiple image upload
uploaded_files = st.file_uploader(
    "Upload one or multiple images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if uploaded_files:

    st.success(f"{len(uploaded_files)} image(s) uploaded successfully!")

    if st.button("🚀 Detect Objects in All Images", type="primary"):

        all_detections = []

        for uploaded_file in uploaded_files:

            st.divider()
            st.subheader(f"📷 Image: {uploaded_file.name}")

            # Read image
            image = Image.open(uploaded_file).convert("RGB")
            image_array = np.array(image)

            # Display original image
            col1, col2 = st.columns(2)

            with col1:
                st.write("Original Image")
                st.image(image, use_container_width=True)

            # YOLO prediction
            with st.spinner(f"Detecting objects in {uploaded_file.name}..."):

                results = model.predict(
                    source=image_array,
                    conf=confidence,
                    verbose=False
                )

            result = results[0]

            # Draw bounding boxes
            annotated_image = result.plot()
            annotated_image = annotated_image[:, :, ::-1]

            output_image = Image.fromarray(annotated_image)

            # Convert to JPG bytes
            image_buffer = io.BytesIO()
            output_image.save(image_buffer, format="JPEG", quality=95)
            jpg_bytes = image_buffer.getvalue()

            with col2:
                st.write("Detection Results")
                st.image(output_image, use_container_width=True)

                st.download_button(
                    label=f"📥 Download {uploaded_file.name} (JPG)",
                    data=jpg_bytes,
                    file_name=f"detected_{uploaded_file.name.rsplit('.', 1)[0]}.jpg",
                    mime="image/jpeg",
                    key=f"download_{uploaded_file.name}"
                )

            # Detection summary
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:

                class_ids = boxes.cls.cpu().numpy().astype(int)
                scores = boxes.conf.cpu().numpy()

                image_detections = []

                for class_id, score in zip(class_ids, scores):

                    detection = {
                        "Image": uploaded_file.name,
                        "Object": model.names[class_id],
                        "Confidence (%)": round(float(score * 100), 2)
                    }

                    image_detections.append(detection)
                    all_detections.append(detection)

                df_image = pd.DataFrame(image_detections)

                st.write("📊 Detection Summary")
                st.dataframe(df_image, use_container_width=True)

                st.info(f"Detected {len(image_detections)} object(s) in this image.")

            else:
                st.warning(f"No objects detected in {uploaded_file.name}.")

        
        # Professional Analytics Dashboard
        st.divider()

        st.title("📊 YOLO Detection Analytics Dashboard")

        if all_detections:

            df_all = pd.DataFrame(all_detections)

            # Summary metrics
            total_objects = len(df_all)
            total_images = len(uploaded_files)
            unique_objects = df_all["Object"].nunique()

            most_detected = (
                df_all["Object"].value_counts().idxmax()
            )

            avg_confidence = df_all["Confidence (%)"].mean()

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Images Processed", total_images)
            col2.metric("Total Objects", total_objects)
            col3.metric("Unique Classes", unique_objects)
            col4.metric("Average Confidence", f"{avg_confidence:.2f}%")

            st.subheader("🏆 Most Frequently Detected Object")

            st.success(f"Most detected object: {most_detected}")

            # Object frequency chart
            st.subheader("📈 Object Frequency Analysis")

            object_counts = (
                df_all["Object"]
                .value_counts()
                .reset_index()
            )

            object_counts.columns = ["Object", "Count"]

            
            fig_frequency = px.bar(
                object_counts,
                x="Object",
                y="Count",
                color="Count",
                text="Count",
                title="📊 Object Detection Frequency",
                template="plotly_dark",
                color_continuous_scale="Teal"
            )

            fig_frequency.update_traces(
                textposition="outside"
            )

            fig_frequency.update_layout(
                xaxis_title="Object Class",
                yaxis_title="Number of Detections",
                showlegend=False
            )

            st.plotly_chart(
                fig_frequency,
                use_container_width=True
            )


            # Confidence chart
            st.subheader("🎯 Confidence Score Analysis")

            
            # Individual Confidence Score Chart
            st.subheader("🎯 Detection Confidence Scores")

            df_confidence = df_all.copy()

            df_confidence["Detection"] = [
                f"Detection {i + 1}"
                for i in range(len(df_confidence))
            ]

            fig_confidence = px.bar(
                df_confidence,
                x="Detection",
                y="Confidence (%)",
                color="Object",
                text="Confidence (%)",
                hover_data=["Object"],
                title="Confidence Score for Each Detection",
                template="plotly_dark"
            )

            fig_confidence.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside"
            )

            fig_confidence.update_layout(
                yaxis_title="Confidence (%)",
                xaxis_title="Detected Objects",
                yaxis_range=[0, 110],
                showlegend=True
            )

            st.plotly_chart(
                fig_confidence,
                use_container_width=True
            )


            fig_confidence.update_layout(
                xaxis_title="Confidence Score (%)",
                yaxis_title="Number of Detections"
            )

            st.plotly_chart(
                fig_confidence,
                use_container_width=True
            )

            # Detection report
            st.subheader("📋 Complete Detection Report")

            st.dataframe(
                df_all,
                use_container_width=True
            )

            # CSV Download
            csv_data = df_all.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="📥 Download Analytics Report (CSV)",
                data=csv_data,
                file_name="yolo_detection_analytics.csv",
                mime="text/csv",
                key="analytics_csv"
            )

        else:
            st.warning("No objects detected in the uploaded images.")

else:
    st.info("👆 Upload one or multiple images to get started.")
