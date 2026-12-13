#!/usr/bin/env python3
"""NBA Predictor AI - version minima (v1).

- Datos: API publica de ESPN (sin clave, sin registro). No oficial: puede cambiar.
- Modelo: Elo con ventaja de local, margen de victoria y descanso (back-to-back).
- Validacion: walk-forward sobre la temporada (cada partido se predice SOLO con
  datos anteriores a ese partido) + pronosticos reales guardados en SQLite.
- Alertas: solo si el historial valida que los pronosticos >= 85 % acertaron
  de verdad >= 85 % (con al menos 30 casos). Si no, NO se envia nada.
- Avisos: ntfy.sh (gratis). Nunca apuesta automaticamente.
"""
import json
import math
import os
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone

MODEL_VERSION = "elo-v1"
THRESHOLD = 0.85          # probabilidad minima para enviar
MIN_BIN_SAMPLES = 30      # casos minimos validados con p >= THRESHOLD
MIN_TOTAL_SAMPLES = 200   # partidos minimos para evaluar el modelo
K = 20.0
HOME_ADV = 100.0          # puntos Elo (~3 puntos de baloncesto)
B2B_PENALTY = 25.0
DB_PATH = os.path.join("data", "nba.db")
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
UA = {"User-Agent": "Mozilla/5.0 (nba-predictor personal use)"}


# ---------------------------------------------------------------- red
LAST_ERROR = {"msg": ""}


def get_json(url, retries=3):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            LAST_ERROR["msg"] = f"HTTP {e.code} en {url}"
            print(f"[aviso] {LAST_ERROR['msg']}", file=sys.stderr)
            if e.code in (400, 403, 404):
                return None
            time.sleep(2 * (i + 1))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            LAST_ERROR["msg"] = f"{type(e).__name__}: {e}"
            print(f"[aviso] fallo {url}: {e}", file=sys.stderr)
            time.sleep(2 * (i + 1))
    return None


def parse_events(data):
    games = []
    for ev in (data or {}).get("events", []):
        try:
            comp = ev["competitions"][0]
            teams = {c["homeAway"]: c for c in comp["competitors"]}
            st = ev["status"]["type"]
            games.append({
                "id": str(ev["id"]),
                "dt": datetime.fromisoformat(ev["date"].replace("Z", "+00:00")),
                "home": teams["home"]["team"]["abbreviation"],
                "away": teams["away"]["team"]["abbreviation"],
                "home_name": teams["home"]["team"]["displayName"],
                "away_name": teams["away"]["team"]["displayName"],
                "hs": int(teams["home"].get("score") or 0),
                "as": int(teams["away"].get("score") or 0),
                "completed": bool(st.get("completed")),
                "state": st.get("state"),
            })
        except (KeyError, IndexError, ValueError):
            continue
    return games


def fetch_games(start, end):
    """Descarga los partidos dia a dia (ESPN no admite bien rangos)."""
    out, seen = [], set()
    d = start
    failures = 0
    while d <= end:
        data = get_json(f"{ESPN}/scoreboard?dates={d:%Y%m%d}")
        if data is None:
            failures += 1
            if failures >= 5 and not out:   # bloqueo claro: no seguir insistiendo
                break
        for g in parse_events(data):
            if g["id"] not in seen:
                seen.add(g["id"])
                out.append(g)
        d += timedelta(days=1)
    return sorted(out, key=lambda g: g["dt"])


def fetch_injuries():
    """{nombre_equipo: ['Jugador (Out)', ...]} - solo informativo."""
    res = {}
    data = get_json(f"{ESPN}/injuries") or {}
    for t in data.get("injuries", []):
        lst = []
        for i in t.get("injuries", []):
            name = (i.get("athlete") or {}).get("displayName")
            status = i.get("status")
            if name and status:
                lst.append(f"{name} ({status})")
        res[t.get("displayName", "")] = lst
    return res


# ---------------------------------------------------------------- modelo
class Elo:
    def __init__(self):
        self.r = {}
        self.last = {}   # equipo -> ultima fecha jugada

    @staticmethod
    def day(dt):
        return (dt - timedelta(hours=8)).date()   # aprox. dia local EE.UU.

    def rating(self, t):
        return self.r.get(t, 1500.0)

    def _b2b(self, t, dt):
        l = self.last.get(t)
        return 1 if l is not None and (self.day(dt) - l).days <= 1 else 0

    def p_home(self, home, away, dt):
        diff = self.rating(home) - self.rating(away) + HOME_ADV
        diff -= B2B_PENALTY * self._b2b(home, dt)
        diff += B2B_PENALTY * self._b2b(away, dt)
        return 1.0 / (1.0 + 10 ** (-diff / 400.0))

    def update(self, g):
        h, a = g["home"], g["away"]
        p = self.p_home(h, a, g["dt"])
        won = 1.0 if g["hs"] > g["as"] else 0.0
        mov = abs(g["hs"] - g["as"])
        elo_w = self.rating(h) - self.rating(a) if won else self.rating(a) - self.rating(h)
        mult = ((mov + 3) ** 0.8) / (7.5 + 0.006 * elo_w)
        delta = K * mult * (won - p)
        self.r[h] = self.rating(h) + delta
        self.r[a] = self.rating(a) - delta
        self.last[h] = self.last[a] = self.day(g["dt"])
        return p, int(won)


def walk_forward(games):
    """Devuelve (modelo entrenado, lista de (p_home, home_won)) sin fuga de datos."""
    m, hist = Elo(), []
    for g in games:
        if g["completed"] and (g["hs"] or g["as"]):
            hist.append(m.update(g))
    return m, hist


# ---------------------------------------------------------------- metricas
def metrics(pairs):
    """pairs = [(p_pick, acierto 0/1)]"""
    n = len(pairs)
    if n == 0:
        return {"n": 0}
    eps = 1e-6
    brier = sum((p - y) ** 2 for p, y in pairs) / n
    ll = -sum(y * math.log(max(p, eps)) + (1 - y) * math.log(max(1 - p, eps))
              for p, y in pairs) / n
    return {"n": n, "acc": sum(y for _, y in pairs) / n, "brier": brier, "logloss": ll}


def to_pick(p_home, home_won):
    """Convierte (p_home, resultado) en (p del equipo elegido, acierto)."""
    if p_home >= 0.5:
        return p_home, home_won
    return 1 - p_home, 1 - home_won


def gate(hist_pairs):
    """Decide si el modelo esta validado para enviar alertas >= THRESHOLD."""
    picks = [to_pick(p, y) for p, y in hist_pairs]
    high = [(p, y) for p, y in picks if p >= THRESHOLD]
    info = {"total": len(picks), "high_n": len(high), "high_acc": None, "ok": False,
            "reason": ""}
    if len(picks) < MIN_TOTAL_SAMPLES:
        info["reason"] = f"pocos partidos validados ({len(picks)}/{MIN_TOTAL_SAMPLES})"
        return info
    base_rate = sum(y for _, y in hist_pairs) / len(hist_pairs)
    brier_model = sum((p - y) ** 2 for p, y in hist_pairs) / len(hist_pairs)
    brier_base = sum((base_rate - y) ** 2 for _, y in hist_pairs) / len(hist_pairs)
    if brier_model >= brier_base:
        info["reason"] = "el modelo no mejora la referencia simple"
        return info
    if len(high) < MIN_BIN_SAMPLES:
        info["reason"] = f"solo {len(high)} casos con prob >= 85 % (minimo {MIN_BIN_SAMPLES})"
        return info
    acc = sum(y for _, y in high) / len(high)
    info["high_acc"] = acc
    if acc < THRESHOLD:
        info["reason"] = f"los casos >= 85 % acertaron {acc:.0%}, por debajo del 85 %"
        return info
    info["ok"] = True
    return info


# ---------------------------------------------------------------- base de datos
def db_connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS predictions(
        game_id TEXT PRIMARY KEY, model TEXT, made_at TEXT, game_dt TEXT,
        home TEXT, away TEXT, p_home REAL, pick TEXT, p_pick REAL,
        market TEXT, result INTEGER, alerted_p REAL)""")
    return con


def settle(con, games):
    done = {g["id"]: g for g in games if g["completed"] and (g["hs"] or g["as"])}
    rows = con.execute("SELECT game_id, pick, home FROM predictions WHERE result IS NULL").fetchall()
    for gid, pick, home in rows:
        g = done.get(gid)
        if g:
            winner = g["home"] if g["hs"] > g["as"] else g["away"]
            con.execute("UPDATE predictions SET result=? WHERE game_id=?",
                        (1 if winner == pick else 0, gid))
    con.commit()


# ---------------------------------------------------------------- avisos
def ntfy(topic, body, title="NBA Predictor AI"):
    req = urllib.request.Request(
        f"https://ntfy.sh/{topic}", data=body.encode("utf-8"),
        headers={"Title": title, "Tags": "basketball", **UA}, method="POST")
    try:
        urllib.request.urlopen(req, timeout=30).read()
        return True
    except Exception as e:  # noqa
        print(f"[aviso] ntfy fallo: {e}", file=sys.stderr)
        return False


def build_message(g, pick, p_pick, ginfo, inj, now):
    pick_name = g["home_name"] if pick == g["home"] else g["away_name"]
    cond = "Local" if pick == g["home"] else "Visitante"
    out_h = inj.get(g["home_name"], [])[:4]
    out_a = inj.get(g["away_name"], [])[:4]
    inj_txt = "; ".join(filter(None, [
        f"{g['home']}: {', '.join(out_h)}" if out_h else "",
        f"{g['away']}: {', '.join(out_a)}" if out_a else ""])) or "sin bajas informadas"
    return (
        "🏀 NBA PREDICTOR AI\n"
        f"📅 Partido: {g['away_name']} @ {g['home_name']}\n"
        f"🎯 Pronóstico: gana {pick_name}\n"
        f"📊 Probabilidad estimada: {p_pick:.0%}\n"
        f"📈 Validación histórica: {ginfo['high_n']} casos ≥85 %, acierto {ginfo['high_acc']:.0%}\n"
        f"🏟️ Condición: {cond}\n"
        f"🩹 Lesiones (informativo, el modelo no las usa): {inj_txt}\n"
        "🧠 Motivo: diferencia de Elo, ventaja de local y descanso.\n"
        f"🕒 Actualizado: {now:%d/%m %H:%M} UTC")


# ---------------------------------------------------------------- principal
def main():
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    send_test = os.environ.get("SEND_TEST", "").lower() in ("1", "true", "yes")
    today = datetime.now(timezone.utc).date()
    season_year = today.year if today.month >= 10 else today.year - 1
    start = date(season_year, 10, 1)

    games = fetch_games(start, today + timedelta(days=2))
    if not games:
        print("Sin datos de ESPN; no se envia nada.")
        if send_test and topic:
            ntfy(topic, "⚠️ No pude leer datos de ESPN en esta ejecución.\n"
                       f"Detalle: {LAST_ERROR['msg'] or 'respuesta vacía (sin partidos)'}")
        return

    model, hist = walk_forward(games)
    con = db_connect()
    settle(con, games)

    # Historial de validacion = walk-forward de la temporada
    ginfo = gate(hist)
    m = metrics([to_pick(p, y) for p, y in hist])
    print(f"Partidos validados: {m.get('n', 0)} | acierto: "
          f"{m.get('acc', 0):.1%} | Brier: {m.get('brier', 0):.3f} | "
          f"LogLoss: {m.get('logloss', 0):.3f}")
    print(f"Filtro >=85 %: {'ABIERTO' if ginfo['ok'] else 'CERRADO - ' + ginfo['reason']}")

    now = datetime.now(timezone.utc)
    inj = fetch_injuries() if ginfo["ok"] else {}
    sent = 0
    for g in games:
        if g["completed"] or g["dt"] <= now or g["dt"] > now + timedelta(hours=36):
            continue
        p_home = model.p_home(g["home"], g["away"], g["dt"])
        pick = g["home"] if p_home >= 0.5 else g["away"]
        p_pick = max(p_home, 1 - p_home)
        row = con.execute("SELECT alerted_p FROM predictions WHERE game_id=?",
                          (g["id"],)).fetchone()
        alerted_p = row[0] if row else None
        con.execute(
            "INSERT INTO predictions(game_id,model,made_at,game_dt,home,away,p_home,pick,p_pick,market) "
            "VALUES(?,?,?,?,?,?,?,?,?,'ganador') ON CONFLICT(game_id) DO UPDATE SET "
            "made_at=excluded.made_at, p_home=excluded.p_home, pick=excluded.pick, p_pick=excluded.p_pick",
            (g["id"], MODEL_VERSION, now.isoformat(), g["dt"].isoformat(),
             g["home"], g["away"], p_home, pick, p_pick))
        if ginfo["ok"] and p_pick >= THRESHOLD:
            # no repetir alertas que no cambiaron (< 3 puntos)
            if alerted_p is None or abs(p_pick - alerted_p) >= 0.03:
                if topic and ntfy(topic, build_message(g, pick, p_pick, ginfo, inj, now)):
                    con.execute("UPDATE predictions SET alerted_p=? WHERE game_id=?",
                                (p_pick, g["id"]))
                    sent += 1
    con.commit()

    live = con.execute("SELECT p_pick, result FROM predictions WHERE result IS NOT NULL").fetchall()
    lm = metrics([(p, y) for p, y in live])
    print(f"Pronosticos en vivo liquidados: {lm.get('n', 0)}")
    print(f"Alertas enviadas: {sent}")

    if send_test and topic:
        estado = ("filtro ABIERTO" if ginfo["ok"] else f"sin alertas: {ginfo['reason']}")
        ntfy(topic, "✅ Prueba correcta: el sistema funciona y puede avisarte.\n"
                    f"Partidos validados: {m.get('n', 0)} · acierto {m.get('acc', 0):.0%}\n"
                    f"Estado: {estado}.\n"
                    "Solo recibirás avisos reales cuando el historial los respalde.",
             title="NBA Predictor AI - prueba")
    con.close()


if __name__ == "__main__":
    main()
