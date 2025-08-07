from flask import Flask, request, jsonify, render_template
import os
from werkzeug.utils import secure_filename
from video_semantics import load_models, process_video_with_profiling

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load models at server start
load_models()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    if 'video' not in request.files:
        return "No video file uploaded", 400

    video = request.files['video']
    if video.filename == '':
        return "No video selected", 400

    filename = secure_filename(video.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    video.save(filepath)

    summary_type = request.form.get("summary_type", "blip")
    sentiment_type = request.form.get("sentiment_type", "xclip")

    results, timings = process_video_with_profiling(filepath, summary_type, sentiment_type)

    summary = (
        results.get("smol_summary")
        or results.get("smol500m_summary")
        or results.get("blip_summary")
        or "No summary generated."
    )

    return jsonify({
        "summary": summary,
        "sentiment": results.get("sentiment", "No sentiment detected."),
        "timings": timings
    })

if __name__ == "__main__":
    app.run(debug=True)