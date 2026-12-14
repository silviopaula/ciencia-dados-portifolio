from pathlib import Path
from html import escape

import re
import mistune
import nbformat

book = nbformat.read("analise.ipynb", as_version=4)
nbformat.validate(book)
parts = ["""<!doctype html>
<html lang="pt-BR"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mais vendas, efeito negativo? | DiD</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#193447;background:#faf9f5;font:17px/1.65 system-ui,sans-serif}
main{width:min(92%,900px);margin:auto;padding:45px 0}
header{letter-spacing:.16em;font:bold 13px system-ui;color:#096658}
h1,h2{font-family:Georgia,serif;line-height:1.08;letter-spacing:-.035em}
h1{font-size:clamp(42px,7vw,76px);margin:24px 0}
h2{font-size:clamp(30px,4vw,42px);border-top:1px solid #bbc9c7;padding-top:30px;margin-top:56px}
a,summary{color:#066759}
nav{display:flex;flex-wrap:wrap;gap:8px;margin:24px 0}
nav a{background:#e4eeea;padding:6px 12px;border-radius:5px;font-size:14px;text-decoration:none}
nav a:hover{text-decoration:underline}
details{margin:18px 0}summary{cursor:pointer;font-weight:600;font-size:14px}
pre{padding:16px;background:#e9efee;overflow:auto;font:14px/1.5 monospace}
div{overflow:auto;margin:18px 0}
table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums;font-size:15px}
td,th{padding:12px;text-align:right;white-space:nowrap;border-bottom:1px solid #d6dfdf}
td:first-child,th:first-child{text-align:left}
th{background:#163849;color:white;white-space:normal;line-height:1.3}
td,th{padding:10px 7px;font-size:14px}
td{white-space:normal}
td:nth-child(3){min-width:75px}
table:has(th:nth-child(9)) td:nth-child(6){font-weight:700;color:#00665e;background:#e2f3ee}
table:has(th:nth-child(9)) td:nth-child(8){font-weight:700}
tr:nth-child(even){background:#eef4f3}
figure{margin:30px 0;padding:16px;background:#153647;color:white;border-radius:12px}
svg{display:block;width:100%;font:bold 17px system-ui}
figcaption{text-align:center;font-size:14px}
@media print{body{font-size:11pt}details{display:none}figure,table{break-inside:avoid}h2,h3{break-after:avoid}td,th{padding:5px;font-size:10pt}*{print-color-adjust:exact}}
</style><main><header>ECONOMETRIA APLICADA &nbsp; / &nbsp; DID</header>"""]
for i, cell in enumerate(book.cells):
    if cell.cell_type == "markdown":
        html = mistune.html(cell.source)
        html = re.sub(r"<h2>([0-9]{2}) ", r'<h2 id="sec\1">\1 ', html)
        parts.append(html)
        if i == 0:
            parts.append("""
<figure><svg viewBox="0 0 600 150" role="img" aria-label="225 vendas observadas superam a projeção de 220 em nível e ficam abaixo da projeção de 229,09 em log">
<g text-anchor="middle" fill="#fff">
<path d="M80 77H520" stroke="#9cb4be" stroke-width="2"/>
<path d="M80 77H320" stroke="#77e5be" stroke-width="5"/>
<path d="M320 77H516.4" stroke="#ffad88" stroke-width="5"/>
<circle cx="80" cy="77" r="8" fill="#77e5be"/><circle cx="320" cy="77" r="9"/><circle cx="516.4" cy="77" r="8" fill="#ffad88"/>
<text x="80" y="30">Em nível</text><text x="80" y="57">220</text>
<text x="320" y="30">Observado</text><text x="320" y="57">225</text>
<text x="516" y="30">Em log</text><text x="516" y="57">229,09</text>
<text x="200" y="120" fill="#77e5be">+5 vendas</text>
<text x="418" y="120" fill="#ffad88">−1,79%</text></g></svg>
<figcaption>Semana 2 · Vendas observadas e duas projeções sem programa</figcaption></figure>""")
            parts.append("""<nav aria-label="Seções">
<a href="#sec03">Comparação DiD</a><a href="#sec06">Monte Carlo</a>
<a href="#sec07">Kennedy e Giles</a><a href="#sec08">Zeng</a>
<a href="#sec09">Poisson</a><a href="#sec10">Pré-tendências</a><a href="#sec11">Conclusões</a></nav>""")
        continue
    assert cell.execution_count is not None
    parts.append(f"<details><summary>Ver código Python · {cell.execution_count}</summary><pre>{escape(cell.source)}</pre></details>")
    for out in cell.outputs:
        if out.output_type == "stream":
            parts.append(f"<p>{escape(out.text)}</p>")
        elif "image/png" in out.data:
            imagem = out.data["image/png"]
            alt = "Estudo de evento e poder do Wald por tamanho amostral" if "estudo_evento.png" in cell.source else "Médias em nível e log"
            parts.append(f'<img style="width:100%;height:auto" alt="{alt}" src="data:image/png;base64,{imagem}">')
        else:
            parts.append("<div>" + out.data["text/html"] + "</div>")
parts.append("</main></html>")
Path("relatorio.html").write_text("\n".join(parts), encoding="utf-8")
