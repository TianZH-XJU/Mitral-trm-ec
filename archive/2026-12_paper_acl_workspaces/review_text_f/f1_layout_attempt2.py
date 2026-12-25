import sys

path = sys.argv[1]
tex = open(path, encoding='utf-8').read()

NL = chr(10)

# Attempt 2: footnotesize -> scriptsize for the four page-8 tables (body + caption, matching tab:testgen's precedent).
repls = [
    ('\\footnotesize' + NL + '\\renewcommand{\\arraystretch}{0.92}' + NL + '\\setlength{\\tabcolsep}{2.5pt}' + NL + '\\caption{Latent-dynamics summaries per architecture', 'tab:latstat'),
    ('\\footnotesize' + NL + '\\renewcommand{\\arraystretch}{0.92}' + NL + '\\caption{The 45-search study', 'tab:opt5'),
    ('\\footnotesize' + NL + '\\renewcommand{\\arraystretch}{0.92}' + NL + '\\caption{Outer-fold confirmation of the three GRU step-size policies', 'tab:alpha_confirm'),
    ('\\footnotesize' + NL + '\\renewcommand{\\arraystretch}{0.92}' + NL + '\\setlength{\\tabcolsep}{2pt}' + NL + '\\caption{Frozen GRU-$s_0$ step-size policy applied without target search', 'tab:trans'),
]
for old, name in repls:
    n = tex.count(old)
    assert n == 1, (name, n)
    tex = tex.replace(old, old.replace('\\footnotesize', '\\scriptsize', 1), 1)

open(path, 'w', encoding='utf-8', newline='').write(tex)
print('applied scriptsize to 4 page-8 tables')
