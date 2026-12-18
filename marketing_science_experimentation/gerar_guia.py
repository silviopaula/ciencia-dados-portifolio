"""Gera um guia ilustrado independente, sem dados do benchmark."""

from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
src = ROOT / "src"
refs = {
    "meta": (
        "Meta · Conversion Lift",
        "https://business.facebook.com/business/measurement/conversion-lift",
    ),
    "cells": (
        "Meta · Lift Studies API",
        "https://developers.facebook.com/docs/marketing-api/guides/lift-studies/v2.9",
    ),
    "ghost": ("Ghost Ads · artigo original", "https://doi.org/10.1509/jmr.15.0297"),
    "gdn": (
        "Estudo na rede do Google",
        "https://marketing.wharton.upenn.edu/wp-content/uploads/2017/08/Johnson-Garrett-PAPER-VERSION-2.pdf",
    ),
    "yahoo": (
        "Yahoo · Pós-leilão",
        "https://www.yahooinc.com/research/publications/incrementality-testing-in-programmatic-advertising-enhanced-precision-with-double-blind-designs",
    ),
    "psa": (
        "When Less Is More",
        "https://www.davidreiley.com/papers/WhenLessIsMore.pdf",
    ),
    "ads": (
        "Google Ads · Experimentos",
        "https://support.google.com/google-ads/answer/10682377",
    ),
    "geo": (
        "Google · Geo Experiments",
        "https://research.google/pubs/measuring-ad-effectiveness-using-geo-experiments/",
    ),
    "match": (
        "Google · Matched Markets",
        "https://research.google/pubs/a-time-based-regression-matched-markets-approach-for-designing-geo-experiments/",
    ),
    "uber": ("Uber · Experimentação", "https://www.uber.com/gb/en/blog/xp/"),
    "door": (
        "DoorDash · Switchback",
        "https://careersatdoordash.com/blog/switchback-tests-and-randomized-experimentation-under-network-effects-at-doordash/",
    ),
    "linkedin": (
        "LinkedIn · Budget split",
        "https://www.linkedin.com/blog/engineering/infrastructure/budget-split-testing",
    ),
    "sat": ("Baird et al. · Saturação", "https://doi.org/10.1162/rest_a_00716"),
    "tsr": ("Johari et al. · Plataformas", "https://arxiv.org/abs/2002.05670"),
    "throt": ("Gui et al. · Throttling", "https://arxiv.org/abs/2112.15155"),
    "lift": ("Meta · GeoLift", "https://github.com/facebookincubator/GeoLift"),
    "bsts": (
        "Google · Séries temporais",
        "https://research.google/pubs/inferring-causal-impact-using-bayesian-structural-time-series-models/",
    ),
}


def link(key):
    if key == "lab":
        return "Exemplo hipotético"
    name, url = refs[key]
    return f'<a href="{url}">{name} ↗</a>'


rows = (src / "guia.txt").read_text(encoding="utf-8-sig").splitlines()
assert len(rows) == 25 * 8, len(rows)
cards = [rows[i : i + 8] for i in range(0, len(rows), 8)]
pages = []


def page(title, body, cls="", anchor=""):
    n = len(pages) + 1
    pages.append(f"""<article class="{cls}" id="{anchor or "p" + str(n)}"><header><b>CIÊNCIA DE MARKETING</b><span>{title}</span></header>
    <main>{body}</main><footer><a href="#indice">Índice das abordagens</a><span>GUIA DE DECISÃO &nbsp; / &nbsp; {n:02}</span></footer></article>""")


def caption(x, y, t, size=14, col="#143640"):
    return f'<text x="{x}" y="{y}" text-anchor="middle" font-family="Arial" font-size="{size}" font-weight="bold" fill="{col}">{escape(t)}</text>'


def icon(x, y, kind, color):
    paths = {
        "people": '<circle cx="0" cy="-7" r="5"/><path d="M-10 12v-3a10 8 0 0 1 20 0v3zM-14 -10a4 4 0 1 0 0 8M14 -10a4 4 0 1 1 0 8M-14 2q-6 0-6 9h5M14 2q6 0 6 9h-5"/>',
        "bid": '<path d="M-17 13h34M-14 8v-9h6v9M-3 8v-15h6v15M8 8v-22h6v22"/>',
        "ad": '<rect x="-18" y="-13" width="36" height="26" rx="4"/><path d="M-18 -6h36M-13 -10h1M-8 -10h1M-4 -1l8 4-8 5z"/>',
        "map": '<path d="M-17 -10l11-4 12 5 11-4v24l-11 4-12-5-11 4zM-6 -14v24M6 -9v24"/><circle cx="0" cy="0" r="2"/>',
        "cart": '<path d="M-19 -13h6l6 19h19l5-14h-28M-3 -2h12"/><circle cx="-5" cy="12" r="2"/><circle cx="10" cy="12" r="2"/>',
        "stop": '<rect x="-12" y="-3" width="24" height="18" rx="3"/><path d="M-7 -3v-5a7 7 0 0 1 14 0v5M0 4v5"/>',
        "clock": '<circle r="15"/><path d="M0 -10v11l7 4"/>',
        "coin": '<ellipse rx="16" ry="6" cy="-9"/><path d="M-16 -9v18a16 6 0 0 0 32 0v-18M-16 0a16 6 0 0 0 32 0"/>',
        "ticket": '<path d="M-17 -10h34v6a4 4 0 0 0 0 8v6h-34v-6a4 4 0 0 0 0-8zM-5 6l10-12"/><circle cx="-6" cy="-4" r="1"/><circle cx="6" cy="4" r="1"/>',
        "check": '<path d="M-13 -13h26v26h-26zM-7 0l5 5 9-10"/>',
        "search": '<circle cx="-4" cy="-4" r="11"/><path d="M4 4l11 11"/>',
        "shop": '<path d="M-16 -4l4-10h24l4 10zM-13 -4v18h26v-18M-5 14v-11h9v11"/>',
        "eye": '<path d="M-19 0Q0 -23 19 0Q0 23 -19 0z"/><circle r="5"/>',
    }
    return f'<g transform="translate({x} {y})" fill="none" stroke="{color}" stroke-width="2.3" stroke-linejoin="round" stroke-linecap="round">{paths[kind]}</g>'


def diagram(num, a, b):
    kinds = [
        "people ad cart people stop cart",
        "eye bid search eye check stop",
        "bid check ad bid check stop",
        "search bid ad search bid stop",
        "coin ad cart coin ad cart",
        "bid check ad bid check stop",
        "people ad cart people ad cart",
        "stop ad ad check bid bid",
        "stop people ticket ad ad ticket",
        "search ad ticket stop stop stop",
        "people bid coin people bid coin",
        "map ad shop map stop shop",
        "map check map map check map",
        "ad stop cart ad ad cart",
        "bid bid shop bid bid shop",
        "bid bid coin bid bid coin",
        "stop map ticket ad map ticket",
        "map clock clock map clock clock",
        "people ticket people people ticket people",
        "map coin ad map stop check",
        "coin bid stop coin coin coin",
        "people shop cart people shop cart",
        "check bid ad stop stop stop",
        "bid search stop bid search ticket",
        "map ad shop map bid search",
    ][num - 1].split()
    svg = ""
    for i, labels in enumerate([a, b]):
        color, bg = [("#006960", "#dff3ed"), ("#405a8a", "#e8edfa")][i]
        y = 6 + 97 * i
        svg += f'<rect x="2" y="{y}" width="668" height="89" rx="13" fill="{bg}"/>'
        for j, t in enumerate(labels.split(";")):
            x = 112 + j * 224
            svg += icon(x, y + 32, kinds[i * 3 + j], color)
            svg += caption(x, y + 73, t, min(16, 330 / max(1, len(t))), color)
            if j < 2:
                sym = "·" if num in (8, 9, 17, 19) else "→"
                svg += caption(x + 112, y + 48, sym, 26, color)
    return f'<svg viewBox="0 0 672 198" role="img" aria-label="{escape(a + " / " + b)}">{svg}</svg>'


def box(title, body, cls=""):
    return f'<div class="box {cls}"><h3>{title}</h3><p>{body}</p></div>'


def flowchart():
    s = ""
    for j, (a, b) in enumerate([(0, 1), (1, 0), (1, 1), (0, 0)]):
        x = 84 + 168 * j
        col = ["#9adfce", "#ffbe88", "#9adfce", "#ffbe88"][j]
        s += (
            icon(x, 34, "people", col)
            + f'<path d="M{x} 65v32m-5-6l5 6 5-6" stroke="{col}" fill="none" stroke-width="2"/>'
        )
        s += icon(x, 132, "ad" if a else "stop", col) + caption(
            x, 177, "Campanha" if a else "Controle", 15, col
        )
        s += icon(x, 223, "cart" if b else "people", col) + caption(
            x, 266, "Comprou" if b else "Não comprou", 15, "white"
        )
    return f'<svg viewBox="0 0 672 280" role="img" aria-label="Há compradores e não compradores no grupo da campanha e no de controle">{s}</svg>'


page(
    "EXPERIMENTAÇÃO E INCREMENTALIDADE",
    f"""
<div class="over">Guia ilustrado para avaliar propostas</div>
<h1>A campanha gerou<br>vendas <em>a mais?</em></h1>
<p class="lead">Como escolher um experimento de marketing, questionar uma consultoria e decidir se a evidência justifica o investimento.</p>
{flowchart()}
<div class="closing">Um cliente pode comprar mesmo sem ver o anúncio. O desafio é descobrir quantas compras mudaram por causa da campanha.</div>
<div class="over">25 fichas &nbsp; · &nbsp; Exemplos hipotéticos &nbsp; · &nbsp; Roteiro de reunião</div>""",
    "cover",
)
page(
    "PONTO DE PARTIDA",
    """
<h2>Comece pela decisão</h2><p class="lead">Primeiro escreva o que a empresa fará com o resultado. A escolha do desenho vem depois.</p>
<div class="choices">"""
    + "".join(
        f'<div><b>{q}</b><p>{a}</p><a href="#d{n}">Ficha {n:02} →</a></div>'
        for q, a, n in [
            (
                "Devo manter a campanha?",
                "Sorteie uma referência sem a campanha e meça todos os elegíveis. Se não houver identificação individual, considere regiões.",
                1,
            ),
            (
                "Poucas pessoas recebem a mídia. Como ganhar precisão?",
                "Peça o histórico do leilão. Verifique se a plataforma registra lance, entrega potencial ou apenas uma previsão.",
                3,
            ),
            (
                "Qual criativo devo usar?",
                "Compare A e B. Se a opção de não anunciar também estiver em pauta, inclua um controle sem mídia.",
                8,
            ),
            (
                "Devo investir mais ou cortar?",
                "Varie o gasto perto do nível atual. Meça o que mudou em receita e margem em relação ao gasto adicional ou evitado.",
                15,
            ),
            (
                "Não consigo identificar cada comprador.",
                "Sorteie cidades quando possível. Se a região já foi escolhida, valide um controle sintético em períodos reservados.",
                12,
            ),
            (
                "Os clientes disputam o mesmo estoque ou orçamento?",
                "Verifique se um grupo altera o resultado do outro. Considere alternância temporal, separação da verba ou randomização bilateral.",
                18,
            ),
        ]
    )
    + """</div>"""
    + box(
        "Pergunta para abrir a reunião",
        "“Se o teste der positivo, qual decisão específica ele autoriza? O que continuaria sem resposta?”",
        "good",
    ),
)
page(
    "EXEMPLO NUMÉRICO",
    """
<h2>Dois lifts, as mesmas 100 compras</h2>
<p class="lead">Imagine 10 mil clientes elegíveis. Apenas 2 mil receberiam publicidade. Na ausência da campanha, 5% de cada grupo comprariam.</p>
<svg viewBox="0 0 660 205" role="img" aria-label="Dez mil pessoas, duas mil alcançáveis. Cem compras incrementais no mesmo público.">
"""
    + "".join(
        f'<circle cx="{24 + 31 * j}" cy="{20 + 31 * i}" r="10" fill="{"#00776b" if j < 4 else "#d4dedc"}"/>'
        for i in range(5)
        for j in range(20)
    )
    + caption(
        325,
        188,
        "Cada ponto representa 100 pessoas. Verde indica quem receberia mídia.",
        15,
    )
    + """
</svg>
<div class="twocol">"""
    + box(
        "Base inteira · 10.000 clientes",
        "<strong>+20% de lift</strong>500 compras sem mídia e 600 com mídia. A conversão vai de 5% para 6%, um ganho de 1 ponto percentual.",
        "good",
    )
    + box(
        "Alcançáveis · 2.000 clientes",
        "<strong>+100% de lift</strong>100 compras sem mídia e 200 com mídia. A conversão vai de 5% para 10%, um ganho de 5 pontos percentuais.",
        "blue",
    )
    + """</div>
<h3>Como conferir a conta</h3><p>As outras 8 mil pessoas fazem 400 compras nas duas políticas. A diferença total continua em 100 compras. O lift cresce porque o denominador passa de 500 para 100.</p>"""
    + box(
        "Se a consultoria disser que a campanha dobrou as vendas",
        "Pergunte “Dobrou entre quem?”. Exija o total de elegíveis, o grupo de referência, a taxa de alcance e o número de vendas adicionais na mesma janela.",
        "risk",
    )
    + """<p class="fine">Exemplo hipotético de duas políticas aplicadas à mesma população. Pressupõe efeito zero fora do público alcançável e ausência de interferência. Os números não são resultados do benchmark.</p>""",
)
page(
    "ROTEIRO DE REUNIÃO",
    """
<h2>O que pedir antes de contratar</h2><p class="lead">Use as perguntas abaixo para comparar fornecedores. Peça exemplos anonimizados ou evidência agregada auditável quando os registros forem restritos.</p>
<div class="questions">"""
    + "".join(
        f"<div><span>□</span><p><b>{q}</b> {a}</p></div>"
        for q, a in [
            (
                "Qual decisão o teste sustenta?",
                "Registre a ação, a alternativa, o público e a janela. Inclua efeitos tardios, devoluções e cancelamentos.",
            ),
            (
                "Quem entra no controle?",
                "Peça a unidade de sorteio, as contagens planejadas e realizadas e as razões de exclusão em cada etapa.",
            ),
            (
                "Quando ocorre o bloqueio?",
                "Solicite a sequência de elegibilidade, lance, vitória, entrega e conversão. Marque o que foi observado, previsto ou inferido.",
            ),
            (
                "Quanto erro a empresa aceita?",
                "Defina a menor diferença comercialmente relevante. Peça poder, tamanho de amostra, número de grupos e regra de parada antes do teste.",
            ),
            (
                "Quem mede as compras?",
                "Confira como as vendas dos dois grupos chegam ao sistema. Exija uma reconciliação com os pedidos internos, incluindo quem não clicou.",
            ),
            (
                "Como evitar um falso vencedor?",
                "Registre a métrica principal, comparações, segmentos e datas de análise. Separe descobertas exploratórias das decisões confirmatórias.",
            ),
            (
                "Qual é a conta econômica?",
                "Peça receita incremental, custo de mídia, descontos, custos variáveis, custo do controle e margem. Verifique se alguma despesa foi descontada duas vezes.",
            ),
            (
                "O que acontece se o resultado for incerto?",
                "Combine por escrito quando escalar, repetir ou parar. Exija os intervalos, as falhas e os resultados desfavoráveis no relatório final.",
            ),
        ]
    )
    + """</div>"""
    + box(
        "Condição para avançar",
        "Se público, controle ou medição forem indefinidos, devolva a proposta. Se a identificação for defensável e a precisão insuficiente, negocie um piloto antes de comprometer toda a verba.",
        "good",
    ),
)
page(
    "NAVEGAÇÃO",
    """<h2>Índice das abordagens</h2><p class="lead">Cada ficha tem duas páginas. A primeira explica o desenho. A segunda mostra como conferir os números e questionar a conclusão.</p><div class="index">"""
    + "".join(
        f'<a href="#d{i}"><b>{i:02}</b> {r[0].split("|")[0]}<span>{2 * i + 4:02}–{2 * i + 5:02}</span></a>'
        for i, r in enumerate(cards, 1)
    )
    + """</div>"""
    + box(
        "Como ler os exemplos de plataformas",
        "Os links registram documentação pública ou pesquisa publicada. Uma implementação histórica não garante que uma conta tenha acesso ao recurso hoje. Peça ao fornecedor a documentação da versão contratada.",
        "blue",
    ),
    anchor="indice",
)
cases = (src / "casos_guia.txt").read_text(encoding="utf-8-sig").strip().splitlines()
assert len(cases) == 10 * len(cards)


def case_page(i, name):
    lines = cases[(i - 1) * 10 : i * 10]
    number, title = lines[0].split("|")
    assert int(number) == i
    table = [row.split("|") for row in lines[2:6]]

    assert all(len(row) == len(table[0]) for row in table)

    def cells(row, tag):
        return "<tr>" + "".join(f"<{tag}>{escape(v)}</{tag}>" for v in row) + "</tr>"

    grid = (
        "<table><thead>"
        + cells(table[0], "th")
        + "</thead><tbody>"
        + "".join(cells(row, "td") for row in table[1:])
        + "</tbody></table>"
    )
    explanations = ""
    for row in lines[6:9]:
        heading, text = row.split("|")
        explanations += (
            f"<section><h3>{escape(heading)}</h3><p>{escape(text)}</p></section>"
        )
    page(
        f"CASO HIPOTÉTICO &nbsp; / &nbsp; {number}",
        f"""
        <a class="back" href="#d{i}">{escape(name)} · voltar à ficha</a>
        <h2>{escape(title)}</h2>
        <p>{escape(lines[1])}</p>
        {grid}{explanations}
        {box("Parecer para a reunião", escape(lines[9]), "decision")}
        """,
        "case",
        f"caso{i}",
    )


for i, card in enumerate(cards, 1):
    header, example, benefit, risk, audit, stop, tech, ref = card
    name, question, category, a, b = header.split("|")
    key, source = ref.split("|")
    page(
        f"{category.upper()} &nbsp; / &nbsp; FICHA {i:02}",
        f"""
    <h2>{name}</h2><p class="lead">{question}</p>
    {diagram(i, a, b)}
    <p class="example">{example}</p>
    <div class="twocol">{box("Quando ajuda", benefit, "good")}{box("Onde pode falhar", risk, "risk")}</div>
    {box("O que pedir à consultoria", audit, "ask")}
    {box("Limite para a decisão", stop, "decision")}
    <div class="details"><p><b>Nota técnica.</b> {tech}</p>
    <p><b>{link(key)}.</b> {source}</p></div>
    <a class="next" href="#caso{i}">Ver o caso comentado &nbsp; →</a>""",
        "card",
        f"d{i}",
    )
    case_page(i, name)
page(
    "MÉTODOS DE ANÁLISE",
    """
<h2>Como o fornecedor fez a conta?</h2><p class="lead">O desenho determina como a comparação é formada. O estimador transforma os dados em uma medida de efeito. Um mesmo teste pode admitir várias análises.</p>"""
    + "".join(
        box(t, s, "method")
        for t, s in [
            (
                "Diferença de médias pós-teste",
                "Compare os grupos sorteados durante a janela definida, incluindo quem não comprou. É uma referência transparente. Peça as médias e os tamanhos de cada grupo.",
            ),
            (
                "Diferenças em diferenças · DiD",
                "Calcule a mudança no tratamento e desconte a mudança no controle. Sem sorteio, a pergunta é se os grupos evoluiriam em paralelo sem campanha. Tendências prévias semelhantes ajudam a avaliar essa premissa, mas não a garantem.",
            ),
            (
                "CUPED e ANCOVA",
                "Use histórico anterior ao teste para reduzir variação. A economia de amostra depende da capacidade desse histórico de prever a compra futura. Recuse o uso de cliques gerados pela própria campanha como ajuste prévio.",
            ),
            (
                "Controle sintético e Synthetic DiD",
                "O primeiro combina regiões para reproduzir o histórico tratado. O segundo pondera também os períodos. Peça a comparação com uma referência simples e o erro em semanas que não foram usadas para escolher os pesos.",
            ),
            (
                "Séries temporais bayesianas · BSTS",
                "O modelo prevê a trajetória sem intervenção a partir do histórico e de séries auxiliares. Se a campanha também atingir essas séries, a previsão fica comprometida. "
                + link("bsts")
                + ". O filtro do laboratório é uma simplificação.",
            ),
            (
                "Preenchimento de matriz",
                "Organize as vendas em regiões por data e estime como seriam as células tratadas sem intervenção usando padrões comuns. Choques exclusivos de um local podem romper o padrão. Teste a previsão em células conhecidas que foram ocultadas.",
            ),
        ]
    ),
)
page(
    "DECISÃO COMERCIAL",
    """
<h2>Do lift à decisão de investimento</h2><p class="lead">Defina o ponto de equilíbrio antes de ver o resultado. A mesma estimativa de vendas pode justificar decisões opostas conforme a margem e a incerteza.</p>"""
    + box(
        "Exemplo hipotético · campanha de R$ 4.000",
        "Cada pedido adicional deixa R$ 50 depois dos custos variáveis e antes da mídia. Para pagar o investimento, são necessários 80 pedidos incrementais. Uma estimativa de 100 pedidos sugere R$ 1.000 de ganho líquido.",
        "blue",
    )
    + """
<svg viewBox="0 0 660 235" role="img" aria-label="Três cenários de intervalo de confiança em pedidos. Acima, cruzando e abaixo do ponto de equilíbrio de 80.">
<path d="M390 40v170" stroke="#a24822" stroke-width="2" stroke-dasharray="5 4"/>
"""
    + caption(390, 25, "Equilíbrio · 80 pedidos", 15, "#a24822")
    + "".join(
        caption(77, y + 5, k)
        + f'<path d="M{150 + 3 * lo} {y}h{3 * (hi - lo)}" stroke="{col}" stroke-width="6" stroke-linecap="round"/><circle cx="{150 + 3 * mid}" cy="{y}" r="8" fill="{col}"/>'
        + caption(150 + 3 * lo, y - 12, str(lo))
        + caption(150 + 3 * hi, y - 12, str(hi))
        for y, k, lo, mid, hi, col in [
            (78, "Escalar", 90, 110, 130, "#006960"),
            (132, "Investigar", 40, 100, 160, "#405a8a"),
            (186, "Rever", 10, 35, 60, "#ac4927"),
        ]
    )
    + """</svg>
<p class="fine">As linhas representam três intervalos hipotéticos de 95% para pedidos adicionais. Cada ponto é a estimativa central. O exemplo supõe custo e margem constantes.</p>"""
    + box(
        "Escalar com acompanhamento",
        "No primeiro caso, até a ponta inferior cobre a mídia. Confirme a capacidade de entrega e se o retorno marginal se mantém com a expansão.",
        "good",
    )
    + box(
        "Investigar antes de ampliar",
        "No segundo, a faixa de 40 a 160 pedidos permite tanto perda de R$ 2.000 como ganho de R$ 4.000. Revise o tamanho do teste e o custo de coletar mais dados.",
        "blue",
    )
    + box(
        "Rever a proposta",
        "No terceiro, mesmo 60 pedidos não pagam a campanha no horizonte analisado. Reavalie custo e oferta. Uma aposta em recompra futura requer evidência específica.",
        "risk",
    ),
)
page(
    "EVIDÊNCIA PÚBLICA",
    """
<h2>O que as plataformas documentam?</h2>
<p class="lead">Uma marca pode usar mais de um método. A coluna decisiva é o que o fornecedor consegue demonstrar na sua conta.</p>"""
    + "".join(
        box(t, s + " " + links, "method")
        for t, s, links in [
            (
                "Google · entrega predita e testes regionais",
                "Há estudo com Predicted Ghost Ads na Google Display Network e publicações sobre experimentos geográficos. Pergunte se o registro de controle é uma entrega suprimida, uma previsão ou outra regra.",
                link("gdn") + " · " + link("geo"),
            ),
            (
                "Meta · Conversion Lift e GeoLift",
                "O Conversion Lift descreve grupos formados por sorteio. GeoLift trabalha com mercados e controles sintéticos. Pergunte se a unidade é uma pessoa ou uma praça e como se forma a referência. O nome do produto não revela todas as etapas do leilão.",
                link("meta") + " · " + link("lift"),
            ),
            (
                "Yahoo · lance e supressão",
                "Há pesquisa sobre cegamento pós-leilão e correspondência de lances. Peça uma demonstração de como o mecanismo impede que o braço influencie a disputa.",
                link("yahoo"),
            ),
            (
                "LinkedIn · divisão de orçamento",
                "A equipe de engenharia descreveu isolamento de verba em testes de marketplace. Pergunte como ficam os saldos quando um dos braços gasta mais rápido.",
                link("linkedin"),
            ),
            (
                "DoorDash · alternância no tempo",
                "O exemplo publicado trata de despacho de entregas. Para transferir o desenho à publicidade, peça um estudo da duração dos efeitos entre blocos.",
                link("door"),
            ),
            (
                "Uber · controle persistente",
                "A plataforma de experimentação descreve um grupo excluído de experimentos de um domínio. Pergunte se a exclusão proposta cobre todos os canais, dados e períodos prometidos.",
                link("uber"),
            ),
        ]
    )
    + box(
        "Se a consultoria disser “usamos a mesma tecnologia”",
        "Peça o estudo público de referência, a lista de diferenças da implementação e uma evidência verificável de cada etapa. Uma referência bibliográfica sozinha não valida o produto oferecido.",
        "risk",
    ),
)
criteria = [
    "Empresa e responsável",
    "Decisão e política de referência",
    "Unidade e momento do sorteio",
    "Registro observado ou previsto",
    "Prova de bloqueio no controle",
    "Vendas de ambos os grupos",
    "Efeito mínimo, poder e duração",
    "Verba, custos e margem",
    "Risco de viés mais importante",
    "Documentos ainda pendentes",
    "Decisão e justificativa",
]
page(
    "FOLHA DE TRABALHO",
    """
<h2>Compare duas propostas</h2><p class="lead">Preencha durante a reunião ou imprima a folha. Registre a evidência apresentada, além da resposta comercial.</p>
<div class="sheet"><b>Critério</b><b>Proposta A</b><b>Proposta B</b>"""
    + "".join(
        f"<span>{q}</span>"
        + "".join(
            f'<div contenteditable="plaintext-only" role="textbox" aria-label="{q} · {letter}"></div>'
            for letter in "AB"
        )
        for q in criteria
    )
    + """</div>"""
    + box(
        "Como fechar a reunião",
        "Avance se a comparação responde à decisão e o risco econômico é aceitável. Peça um piloto se faltar precisão. Suspenda a recomendação se a referência for inválida, a mensuração desigual ou os dados essenciais não puderem ser verificados.",
        "good",
    )
    + """<p class="fine">O preenchimento fica apenas na página aberta. Antes de sair, salve em PDF. Use notas breves e confira a prévia de impressão caso precise de mais espaço.</p>""",
)
css = (src / "guia.css").read_text(encoding="utf-8-sig")
html = f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Guia de decisão · Experimentos de marketing</title><style>{css}</style></head><body>
<nav><a href="#indice">Índice</a><a href="#p4">Roteiro de reunião</a><a href="#p56">Métodos</a><a href="#p57">Decisão</a><a href="#p58">Plataformas</a><a href="#p59">Comparar propostas</a><button onclick="window.print()">Imprimir / Salvar em PDF</button></nav>
{"".join(pages)}</body></html>"""
(ROOT / "guia-experimentacao.html").write_text(html, encoding="utf8")
