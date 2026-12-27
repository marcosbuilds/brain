"""Local HTTP fixture for browser integration checks; it never calls a model."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from uuid import UUID


fixture = {
    "status": "revisar",
    "summary": "Validar identificadores antes da resposta e medir o custo de uma confirmação adicional.",
    "agreement": ["Medir identificadores inventados em uma amostra rotulada."],
    "conflicts": [{
        "topic": "Validação síncrona",
        "position_a": "O revisor de plataforma teme que uma consulta externa acrescente latência.",
        "position_b": "A análise de qualidade recomenda a confirmação antes de responder.",
    }],
    "solvers": [
        {"id": "quality", "name": "Qualidade e evidência",
         "proposal": "Cruzar cada ID gerado com a fonte autorizada antes de responder.",
         "evidence": "Separar uma amostra de 200 respostas com IDs verificáveis.",
         "assumption": "A equipe consegue rotular o valor correto.",
         "risk": "Uma fonte incompleta pode gerar rejeições incorretas."},
        {"id": "platform", "name": "Arquitetura e latência",
         "proposal": "Medir cache e consulta local antes de adicionar uma chamada de rede.",
         "evidence": "Registrar p50 e p95 da verificação na mesma carga.",
         "assumption": "Há uma fonte local disponível para validação.",
         "risk": "Cache desatualizado pode confirmar um ID antigo."},
        {"id": "adversary", "name": "Falha e contraprova",
         "proposal": "Falhar fechado quando a origem estiver indisponível.",
         "evidence": "Testar IDs válidos, inexistentes, repetidos e respostas lentas.",
         "assumption": "A demora pode ser apresentada sem inventar uma confirmação.",
         "risk": "Bloquear uma resposta correta é mais visível do que uma resposta lenta."},
    ],
    "experiment": {
        "control": "Resposta atual sem validação do identificador.",
        "candidate": "Resposta com confirmação do identificador na origem local.",
        "sample": "200 pedidos rotulados, divididos aleatoriamente em controle e candidato.",
        "primary_metric": "Taxa de IDs inventados.",
        "pass_threshold": "0 IDs inválidos em 100 respostas, sem aumento de p95 acima de 300 ms.",
        "duration": "2 semanas",
        "stop_rule": "Interromper se qualquer resposta mostrar como confirmado um ID inexistente.",
    },
    "confidence": {"level": 0.62, "basis": "Baixa, pois a amostra ainda precisa de rótulos revisados."},
    "next_decision": "Revisar os primeiros 200 casos e medir p95 antes de ativar uma verificação síncrona.",
}


class Handler(BaseHTTPRequestHandler):
    server_version = "LocalFixture/1"

    def do_GET(self):
        if self.path != "/__metrics":
            self.send_error(404)
            return
        payload = json.dumps(self.server.request_log).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _cors(self):
        origin = self.headers.get("Origin", "")
        if origin in {"http://127.0.0.1:4178", "http://localhost:4178"}:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Credentials", "true")
            self.send_header("Vary", "Origin")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self):
        if self.path != "/api/evaluation/analyze":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(min(length, 40_000))
        try:
            request = json.loads(raw)
            UUID(request["request_id"])
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            self.send_error(422)
            return
        self.server.request_log.append({
            "request_uuid_valid": True,
            "scenario_length": len(request.get("scenario", "")),
            "hypothesis_length": len(request.get("hypothesis", "")),
            "metric_length": len(request.get("metric", "")),
        })
        payload = json.dumps({
            "status": "ok", "request_id": request["request_id"], "analysis": fixture,
        }, ensure_ascii=False).encode()
        self.send_response(200)
        self._cors()
        self.send_header("Access-Control-Allow-Credentials", "true")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt: str, *args) -> None:
        return


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 4179), Handler)
    server.request_log = []
    print("fixture listening on 127.0.0.1:4179", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
