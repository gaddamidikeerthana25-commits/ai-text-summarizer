from flask import Flask, jsonify, render_template, request
from summarizer import bart_summary, lsa_summary

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500_000


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/summarize")
def summarize():
    data = request.get_json(silent=True)
    text = data.get("text") if isinstance(data, dict) else None
    if not isinstance(text, str) or not text.strip():
        return jsonify(error="Paste some text to summarize."), 400
    text = " ".join(text.split())
    if len(text.split()) < 30:
        return jsonify(error="Add at least 30 words so there is something to summarize."), 400
    if len(text) > 50_000:
        return jsonify(error="Text is too long. Keep it under 50,000 characters."), 400
    try:
        return jsonify(bart=bart_summary(text), lsa=lsa_summary(text))
    except Exception:
        app.logger.exception("Summarization failed")
        return jsonify(error="Summarization failed. Please try again."), 500


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Text is too long."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
