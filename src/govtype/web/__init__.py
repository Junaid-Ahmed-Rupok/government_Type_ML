"""Flask application factory: a live demo page and a small JSON API."""

from __future__ import annotations

from typing import Any

from flask import Flask, Response, jsonify, render_template, request

from govtype.predictor import InvalidProfile, Predictor
from govtype.schema import GROUPS

CSP = "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'"


def create_app(predictor: Predictor | None = None) -> Flask:
    """Build the app. Tests can pass their own predictor."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    app.json.sort_keys = False  # type: ignore[attr-defined]
    model = predictor or Predictor.load()

    @app.get("/")
    def home() -> str:
        groups = [(g, [f for f in model.features if f.group == g]) for g in GROUPS]
        return render_template(
            "index.html",
            groups=[(g, fs) for g, fs in groups if fs],
            ranges=model.ranges,
            classes=model.classes,
            start=model.typical_profile("Hybrid"),
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model_version": model.version}

    @app.get("/api/v1/profiles")
    def profiles() -> dict[str, Any]:
        return {c: model.typical_profile(c) for c in model.classes}

    @app.post("/api/v1/predict")
    def predict() -> dict[str, Any]:
        return model.predict(request.get_json()).to_dict()

    @app.errorhandler(InvalidProfile)
    def invalid(exc: InvalidProfile) -> tuple[Response, int]:
        return jsonify(error="invalid profile", fields=exc.errors), 422

    @app.after_request
    def secure(response: Response) -> Response:
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    return app
