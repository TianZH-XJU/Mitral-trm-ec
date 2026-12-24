import sys

path = sys.argv[1]
tex = open(path, encoding='utf-8').read()

# Attempt 5: final layout nudge: arraystretch 0.90 -> 0.88, captionskip 2pt/1pt -> 1.5pt/1pt.
n1 = tex.count('\\renewcommand{\\arraystretch}{0.90}')
assert n1 == 7, n1
tex = tex.replace('\\renewcommand{\\arraystretch}{0.90}', '\\renewcommand{\\arraystretch}{0.88}')

n2 = tex.count('\\setlength{\\abovecaptionskip}{2pt}')
assert n2 == 9, n2
tex = tex.replace('\\setlength{\\abovecaptionskip}{2pt}', '\\setlength{\\abovecaptionskip}{1.5pt}')

open(path, 'w', encoding='utf-8', newline='').write(tex)
print('attempt5 applied: arraystretch 0.88; abovecaptionskip 1.5pt')
