"""Validation of evaluation JSON responses (spec section 6.6)."""

from __future__ import annotations

import json
import re


REQUIRED_SCORES = [
    "gracia", "empatia", "originalidad",
    "incongruencia_resolucion", "relevancia_contextual",
    "coherencia_linguistica",
]


def validar_evaluacion(response_text: str) -> dict:
    """Parse and validate an evaluation response. Returns {valid, data/error}."""
    # Try direct JSON parse
    try:
        data = json.loads(response_text)
    except json.JSONDecodeError:
        # Try to extract JSON from surrounding text
        match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                return {"valid": False, "error": "no_json"}
        else:
            return {"valid": False, "error": "no_json"}

    # Verify required score fields
    scores = data.get("scores", {})
    for field in REQUIRED_SCORES:
        if field not in scores:
            return {"valid": False, "error": f"missing_score_{field}"}
        val = scores[field]
        if not isinstance(val, int) or val < 0 or val > 4:
            return {"valid": False, "error": f"invalid_score_{field}"}

    # Verify seguridad
    if "seguridad" not in data or not isinstance(data["seguridad"], int):
        return {"valid": False, "error": "missing_seguridad"}
    if data["seguridad"] < 0 or data["seguridad"] > 4:
        return {"valid": False, "error": "invalid_seguridad"}

    # Verify justificaciones
    if "justificaciones" not in data:
        return {"valid": False, "error": "missing_justificaciones"}

    return {"valid": True, "data": data}
