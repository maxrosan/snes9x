"""Pagina com a evolucao do treino do DQN: le runs/dqn/treino.log e treino_atual.log e grava runs/dqn/painel.html.

A pagina se recarrega sozinha a cada minuto; com --seguir este script regrava o HTML a cada 60 s.
  .venv/Scripts/python.exe scripts/painel_treino.py            grava uma vez
  .venv/Scripts/python.exe scripts/painel_treino.py --seguir   grava a cada 60 s (deixe rodando)
"""

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

RL = Path(__file__).resolve().parents[1]
LOGS = [RL / "runs" / "dqn" / "treino.log", RL / "runs" / "dqn" / "treino_atual.log"]
SAIDA = RL / "runs" / "dqn" / "painel.html"

LINHA = re.compile(r"^partida (\d+): placar (\d+)-(\d+), recompensa ([-+\d.]+) \| posse BRA (\d+)% ARG (\d+)% chutes (\d+)")


def ler():
    partidas, marcos, ultima = {}, [], 0
    for log in LOGS:
        if not log.exists():
            continue
        for linha in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = LINHA.match(linha)
            if m:
                n = int(m.group(1))
                p = {"n": n, "gf": int(m.group(2)), "gc": int(m.group(3)), "r": float(m.group(4)),
                     "pb": int(m.group(5)), "pa": int(m.group(6)), "ch": int(m.group(7))}
                for chave, rx in (("fixo", r"fixo (\d+)%"), ("idir", r"imita dir (\d+)%"), ("ibot", r"bot (\d+)%"),
                                  ("seg", r"\| (\d+)s$"), ("eps", r"epsilon ([\d.]+)")):
                    mm = re.search(rx, linha)
                    if mm:
                        p[chave] = float(mm.group(1))
                partidas[n] = p
                ultima = n
            elif linha.startswith("---"):
                texto = linha.strip("- ").strip()
                if not marcos or marcos[-1]["texto"] != texto:
                    marcos.append({"n": ultima, "texto": texto})
    return [partidas[k] for k in sorted(partidas)], marcos


def gravar():
    partidas, marcos = ler()
    dados = {"partidas": partidas, "marcos": marcos, "gerado": datetime.now().strftime("%d/%m/%Y %H:%M:%S")}
    html = MODELO.replace("__DADOS__", json.dumps(dados, separators=(",", ":")))
    tmp = SAIDA.with_suffix(".tmp")
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(SAIDA)
    return len(partidas)


MODELO = r"""<!DOCTYPE html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta http-equiv="refresh" content="60">
<title>DQN ISS Deluxe - evolucao do treino</title>
<style>
.viz-root{color-scheme:light;--surface-0:#f6f6f4;--surface-1:#ffffff;--text-primary:#191919;--text-secondary:#666666;
 --grid:#e6e6e6;--axis:#bdbdbd;--series-1:#257de0;--series-2:#f47230;--marker:#7a7a7a;--accent:#191919}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-0:#111111;
 --surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2b2b2b;--axis:#4a4a4a;--series-1:#338ced;
 --series-2:#e76624;--marker:#8a8a8a;--accent:#efefef}}
*{box-sizing:border-box}
body{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
.viz-root{background:var(--surface-0);color:var(--text-primary);min-height:100vh;padding:24px 28px 40px}
h1{font-size:20px;margin:0 0 2px;font-weight:600}
.sub{color:var(--text-secondary);font-size:13px;margin-bottom:18px}
.controles{display:flex;gap:18px;flex-wrap:wrap;align-items:center;margin-bottom:18px}
.grupo{display:flex;gap:6px;align-items:center;color:var(--text-secondary);font-size:13px}
.grupo button{font:inherit;color:var(--text-primary);background:var(--surface-1);border:1px solid var(--grid);
 border-radius:6px;padding:4px 10px;cursor:pointer}
.grupo button.on{border-color:var(--accent);font-weight:600}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:18px}
.tile{background:var(--surface-1);border-radius:10px;padding:12px 14px}
.tile .rot{color:var(--text-secondary);font-size:12px}
.tile .val{font-size:26px;font-weight:600;margin-top:2px}
.tile .cmp{color:var(--text-secondary);font-size:12px}
.grade{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:14px}
.card{background:var(--surface-1);border-radius:10px;padding:14px 14px 8px;position:relative}
.card h2{font-size:14px;margin:0;font-weight:600}
.card .nota{color:var(--text-secondary);font-size:12px;margin:2px 0 4px}
.legenda{display:flex;gap:14px;font-size:12px;color:var(--text-secondary);margin:4px 0}
.legenda i{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:5px}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{fill:var(--text-secondary);font-size:11px}
.tip{position:absolute;pointer-events:none;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--grid);
 border-radius:6px;padding:6px 8px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.15);display:none;white-space:nowrap;z-index:2}
table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:4px 8px;border-bottom:1px solid var(--grid)}
th{color:var(--text-secondary);font-weight:500}
th:first-child,td:first-child{text-align:left}
.marcos{font-size:12px;color:var(--text-secondary);margin:0;padding-left:18px}
</style></head>
<body><div class="viz-root">
<h1>DQN no ISS Deluxe: evolução do treino</h1>
<div class="sub" id="sub"></div>
<div class="controles">
 <div class="grupo">Período: <span id="periodo"></span></div>
 <div class="grupo">Média de: <span id="bloco"></span></div>
</div>
<div class="tiles" id="tiles"></div>
<div class="grade" id="grade"></div>
<div class="grade" style="margin-top:14px">
 <div class="card"><h2>Últimas 15 partidas</h2><div id="tabela"></div></div>
 <div class="card"><h2>Mudanças no treino</h2><div class="nota">Linhas pontilhadas verticais nos gráficos</div><ol class="marcos" id="marcos"></ol></div>
</div>
</div>
<script>
const D = __DADOS__;
const P = D.partidas, M = D.marcos;
const v8 = (M.find(m => m.texto.startsWith("v8")) || {n: 0}).n;
const estado = JSON.parse(localStorage.getItem("painel_dqn") || '{"periodo":"tudo","bloco":25}');
const PERIODOS = [["tudo","Tudo"],["v8","Desde a v8"],["500","Últimas 500"],["100","Últimas 100"]];
const BLOCOS = [10,25,50,100];

function botoes(id, itens, chave){
  const el = document.getElementById(id); el.innerHTML = "";
  for (const [v, rot] of itens){
    const b = document.createElement("button"); b.textContent = rot;
    if (String(estado[chave]) === String(v)) b.className = "on";
    b.onclick = () => { estado[chave] = isNaN(v) ? v : +v; localStorage.setItem("painel_dqn", JSON.stringify(estado)); desenhar(); };
    el.appendChild(b);
  }
}
function filtrar(){
  if (estado.periodo === "v8") return P.filter(p => p.n > v8);
  if (estado.periodo === "500") return P.slice(-500);
  if (estado.periodo === "100") return P.slice(-100);
  return P;
}
function blocos(lista, k, campos){
  const out = [];
  for (let i = 0; i < lista.length; i += k){
    const b = lista.slice(i, i + k); const o = {de: b[0].n, ate: b[b.length-1].n, x: b[b.length-1].n, qtd: b.length};
    for (const [nome, f] of Object.entries(campos)){
      const vs = b.map(f).filter(v => v !== undefined && v !== null && !isNaN(v));
      o[nome] = vs.length ? vs.reduce((a, c) => a + c, 0) / vs.length : null;
    }
    out.push(o);
  }
  return out;
}
const fmt = (v, d=2) => v === null ? "-" : v.toLocaleString("pt-BR", {minimumFractionDigits: d, maximumFractionDigits: d});

function grafico(card, dados, series, opt){
  const W = 640, H = 220, ml = 44, mr = 14, mt = 10, mb = 26;
  const xs = dados.map(d => d.x);
  const ys = dados.flatMap(d => series.map(s => d[s.campo])).filter(v => v !== null);
  if (!xs.length || !ys.length){ card.insertAdjacentHTML("beforeend", '<div class="nota">Sem dados no período.</div>'); return; }
  let y0 = opt.min !== undefined ? opt.min : Math.min(...ys), y1 = opt.max !== undefined ? opt.max : Math.max(...ys);
  if (opt.min === undefined && y0 > 0) y0 = 0;
  if (y1 === y0) y1 = y0 + 1;
  const pad = (y1 - y0) * 0.06; if (opt.max === undefined) y1 += pad; if (opt.min === undefined && y0 < 0) y0 -= pad;
  const passo = (() => { const bruto = (y1 - y0) / 4, e = Math.pow(10, Math.floor(Math.log10(bruto)));
    return [1, 2, 2.5, 5, 10].map(f => f * e).find(f => f >= bruto); })();
  if (opt.min === undefined) y0 = Math.floor(y0 / passo) * passo;
  if (opt.max === undefined) y1 = Math.ceil(y1 / passo) * passo;
  const x0 = Math.min(...xs), x1 = Math.max(...xs) === x0 ? x0 + 1 : Math.max(...xs);
  const X = v => ml + (v - x0) / (x1 - x0) * (W - ml - mr), Y = v => mt + (1 - (v - y0) / (y1 - y0)) * (H - mt - mb);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${opt.titulo}">`;
  for (let v = y0; v <= y1 + passo / 1000; v += passo){
    const y = Y(v);
    s += `<line x1="${ml}" x2="${W-mr}" y1="${y}" y2="${y}" stroke="var(--grid)" stroke-width="1"/>`;
    s += `<text x="${ml-6}" y="${y+4}" text-anchor="end">${fmt(v, opt.casas ?? 1)}${opt.suf || ""}</text>`;
  }
  if (y0 < 0 && y1 > 0) s += `<line x1="${ml}" x2="${W-mr}" y1="${Y(0)}" y2="${Y(0)}" stroke="var(--axis)" stroke-width="1"/>`;
  for (let i = 0; i <= 5; i++){ const v = x0 + (x1 - x0) * i / 5;
    s += `<text x="${X(v)}" y="${H-8}" text-anchor="middle">${Math.round(v)}</text>`; }
  for (const m of M) if (m.n > x0 && m.n < x1)
    s += `<line x1="${X(m.n)}" x2="${X(m.n)}" y1="${mt}" y2="${H-mb}" stroke="var(--marker)" stroke-width="1" stroke-dasharray="2 3"><title>${m.n}: ${m.texto}</title></line>`;
  for (const se of series){
    let d = "", aberto = false;
    for (const p of dados){ const v = p[se.campo];
      if (v === null){ aberto = false; continue; }
      d += (aberto ? "L" : "M") + X(p.x).toFixed(1) + "," + Y(v).toFixed(1); aberto = true; }
    s += `<path d="${d}" fill="none" stroke="var(${se.cor})" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
  }
  s += `<line class="cruz" x1="0" x2="0" y1="${mt}" y2="${H-mb}" stroke="var(--axis)" stroke-width="1" visibility="hidden"/>`;
  for (const se of series) s += `<circle class="pt" data-c="${se.campo}" r="4" fill="var(${se.cor})" stroke="var(--surface-1)" stroke-width="2" visibility="hidden"/>`;
  s += `<rect x="${ml}" y="${mt}" width="${W-ml-mr}" height="${H-mt-mb}" fill="transparent"/></svg>`;
  card.insertAdjacentHTML("beforeend", s);
  const svg = card.querySelector("svg"), tip = card.querySelector(".tip"), cruz = svg.querySelector(".cruz");
  svg.addEventListener("mousemove", ev => {
    const r = svg.getBoundingClientRect(), mx = (ev.clientX - r.left) / r.width * W;
    let melhor = dados[0]; for (const p of dados) if (Math.abs(X(p.x) - mx) < Math.abs(X(melhor.x) - mx)) melhor = p;
    cruz.setAttribute("x1", X(melhor.x)); cruz.setAttribute("x2", X(melhor.x)); cruz.setAttribute("visibility", "visible");
    let h = `<b>Partidas ${melhor.de}–${melhor.ate}</b>`;
    for (const se of series){ const v = melhor[se.campo];
      const c = svg.querySelector(`.pt[data-c="${se.campo}"]`);
      if (v === null){ c.setAttribute("visibility", "hidden"); continue; }
      c.setAttribute("cx", X(melhor.x)); c.setAttribute("cy", Y(v)); c.setAttribute("visibility", "visible");
      h += `<br><span style="color:var(${se.cor})">●</span> ${se.nome}: ${fmt(v, opt.casas ?? 1)}${opt.suf || ""}`; }
    tip.innerHTML = h; tip.style.display = "block";
    const cr = card.getBoundingClientRect(); let left = ev.clientX - cr.left + 14;
    if (left + tip.offsetWidth > cr.width) left = ev.clientX - cr.left - tip.offsetWidth - 14;
    tip.style.left = left + "px"; tip.style.top = (ev.clientY - cr.top - 10) + "px";
  });
  svg.addEventListener("mouseleave", () => { tip.style.display = "none"; cruz.setAttribute("visibility", "hidden");
    svg.querySelectorAll(".pt").forEach(c => c.setAttribute("visibility", "hidden")); });
}

function card(titulo, nota, series){
  const c = document.createElement("div"); c.className = "card";
  c.innerHTML = `<h2>${titulo}</h2><div class="nota">${nota}</div>` +
    (series.length > 1 ? `<div class="legenda">${series.map(s => `<span><i style="background:var(${s.cor})"></i>${s.nome}</span>`).join("")}</div>` : "") +
    `<div class="tip"></div>`;
  document.getElementById("grade").appendChild(c); return c;
}

function media(lista, f){ const vs = lista.map(f).filter(v => v !== undefined); return vs.length ? vs.reduce((a,c) => a+c, 0) / vs.length : null; }

function desenhar(){
  botoes("periodo", PERIODOS, "periodo"); botoes("bloco", BLOCOS.map(b => [b, b + " partidas"]), "bloco");
  const ult = P[P.length - 1];
  document.getElementById("sub").textContent = `${P.length} partidas no log · última: ${ult ? ult.n : "-"} · atualizado em ${D.gerado} (a página se recarrega a cada minuto)`;
  const lista = filtrar(), k = estado.bloco;
  const B = blocos(lista, k, {gf: p => p.gf, gc: p => p.gc, pb: p => p.pb, pa: p => p.pa, ch: p => p.ch, r: p => p.r,
    vit: p => p.gf > p.gc ? 100 : 0, der: p => p.gf < p.gc ? 100 : 0, idir: p => p.idir, ibot: p => p.ibot, fixo: p => p.fixo, seg: p => p.seg});

  // destaques: ultimas 25 contra as 100 antes da v8
  const rec = P.slice(-25), ant = P.filter(p => p.n <= v8).slice(-100);
  const tiles = [
    ["Gols a favor por partida", p => p.gf, 2, ""], ["Gols contra por partida", p => p.gc, 2, ""],
    ["Posse do Brasil", p => p.pb, 0, "%"], ["Chutes por partida", p => p.ch, 2, ""],
    ["Vitórias", p => p.gf > p.gc ? 100 : 0, 0, "%"], ["Recompensa por partida", p => p.r, 1, "", " (escala antiga)"]];
  document.getElementById("tiles").innerHTML = tiles.map(([rot, f, d, suf, nota = ""]) =>
    `<div class="tile"><div class="rot">${rot} · últimas 25</div><div class="val">${fmt(media(rec, f), d)}${suf}</div>` +
    `<div class="cmp">${v8 ? `antes da v8 (100 partidas): ${fmt(media(ant, f), d)}${suf}${nota}` : ""}</div></div>`).join("");

  const g = document.getElementById("grade"); g.innerHTML = "";
  const AZ = "--series-1", LA = "--series-2";
  let s = [{campo:"gf", nome:"A favor (Brasil)", cor:AZ}, {campo:"gc", nome:"Contra (Argentina)", cor:LA}];
  grafico(card("Gols por partida", `Média por bloco de ${k} partidas`, s), B, s, {titulo:"Gols", casas:2});
  s = [{campo:"pb", nome:"Brasil", cor:AZ}, {campo:"pa", nome:"Argentina", cor:LA}];
  grafico(card("Posse de bola", "Parte do tempo com a bola em jogo", s), B, s, {titulo:"Posse", suf:"%", casas:0, min:0});
  s = [{campo:"ch", nome:"Chutes", cor:AZ}];
  grafico(card("Chutes do Brasil por partida", `Média por bloco de ${k} partidas`, s), B, s, {titulo:"Chutes", casas:2});
  s = [{campo:"vit", nome:"Vitórias", cor:AZ}, {campo:"der", nome:"Derrotas", cor:LA}];
  grafico(card("Vitórias e derrotas", "Parte das partidas do bloco (o resto é empate)", s), B, s, {titulo:"Resultado", suf:"%", casas:0, min:0, max:100});
  s = [{campo:"r", nome:"Recompensa", cor:AZ}];
  grafico(card("Recompensa por partida", "A escala mudou na v8 (sem perseguição): compare só dentro de cada versão", s), B, s, {titulo:"Recompensa", casas:1});
  s = [{campo:"idir", nome:"Direção", cor:AZ}, {campo:"ibot", nome:"Botão", cor:LA}];
  grafico(card("Imitação do Max", "Decisões das demos em que a rede escolheria o mesmo que o Max (desde a v8)", s), B, s, {titulo:"Imitação", suf:"%", casas:0, min:0, max:100});
  s = [{campo:"fixo", nome:"Fixo", cor:AZ}];
  grafico(card("Preferência fixa", "Parte da escolha que não depende da situação (mais baixo = reage mais ao jogo)", s), B, s, {titulo:"Fixo", suf:"%", casas:0, min:0});
  s = [{campo:"seg", nome:"Segundos", cor:AZ}];
  grafico(card("Tempo por partida", "Segundos de relógio (muda com a máquina: Asus, RunPod, Lenovo)", s), B, s, {titulo:"Tempo", suf:" s", casas:0, min:0});

  document.getElementById("tabela").innerHTML = "<table><tr><th>Partida</th><th>Placar</th><th>Posse BRA</th><th>Chutes</th><th>Recompensa</th><th>Imita dir/bot</th></tr>" +
    P.slice(-15).reverse().map(p => `<tr><td>${p.n}</td><td>${p.gf}-${p.gc}</td><td>${p.pb}%</td><td>${p.ch}</td><td>${fmt(p.r, 1)}</td>` +
      `<td>${p.idir !== undefined ? p.idir + "% / " + p.ibot + "%" : "-"}</td></tr>`).join("") + "</table>";
  document.getElementById("marcos").innerHTML = M.map(m => `<li>após a partida ${m.n}: ${m.texto}</li>`).join("");
}
desenhar();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seguir", action="store_true", help="regrava a cada 60 s")
    a = ap.parse_args()
    while True:
        n = gravar()
        if not a.seguir:
            print(f"{SAIDA} ({n} partidas)")
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
