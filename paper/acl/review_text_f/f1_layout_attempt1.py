import sys

path = sys.argv[1]
tex = open(path, encoding='utf-8').read()

NL = chr(10)
STRETCH = '\\renewcommand{\\arraystretch}{0.92}' + NL

anchors = [
    ('\\footnotesize' + NL + '\\caption{Threshold halting on the 256-example', 'tab:halt12'),
    ('\\scriptsize' + NL + '\\setlength{\\tabcolsep}{2.5pt}' + NL + '\\caption{The frozen rule on the official COGS splits', 'tab:testgen'),
    ('\\footnotesize' + NL + '\\caption{Halt/forced-$e_3$ median wall-clock ratio', 'tab:wall'),
    ('\\footnotesize' + NL + '\\setlength{\\tabcolsep}{2.5pt}' + NL + '\\caption{Latent-dynamics summaries per architecture', 'tab:latstat'),
    ('\\footnotesize' + NL + '\\caption{The 45-search study', 'tab:opt5'),
    ('\\footnotesize' + NL + '\\caption{Outer-fold confirmation of the three GRU step-size policies', 'tab:alpha_confirm'),
    ('\\footnotesize' + NL + '\\setlength{\\tabcolsep}{2pt}' + NL + '\\caption{Frozen GRU-$s_0$ step-size policy applied without target search', 'tab:trans'),
]

for anchor, name in anchors:
    n = tex.count(anchor)
    assert n == 1, (name, n)
    tex = tex.replace(anchor, anchor.replace('\\footnotesize' + NL, '\\footnotesize' + NL + STRETCH).replace('\\scriptsize' + NL, '\\scriptsize' + NL + STRETCH), 1)

open(path, 'w', encoding='utf-8', newline='').write(tex)
print('applied arraystretch 0.92 to 7 tables')
