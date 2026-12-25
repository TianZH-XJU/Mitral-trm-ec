import sys

path = sys.argv[1]
tex = open(path, encoding='utf-8').read()

# Attempt 4: tighten arraystretch 0.92 -> 0.90 and caption skips 3pt/2pt -> 2pt/1pt.
n1 = tex.count('\\renewcommand{\\arraystretch}{0.92}')
assert n1 == 7, n1
tex = tex.replace('\\renewcommand{\\arraystretch}{0.92}', '\\renewcommand{\\arraystretch}{0.90}')

n2 = tex.count('\\setlength{\\abovecaptionskip}{3pt}')
assert n2 == 9, n2
tex = tex.replace('\\setlength{\\abovecaptionskip}{3pt}', '\\setlength{\\abovecaptionskip}{2pt}')
n3 = tex.count('\\setlength{\\belowcaptionskip}{2pt}')
assert n3 == 9, n3
tex = tex.replace('\\setlength{\\belowcaptionskip}{2pt}', '\\setlength{\\belowcaptionskip}{1pt}')

open(path, 'w', encoding='utf-8', newline='').write(tex)
print('attempt4 applied: arraystretch 0.90; captionskip 2pt/1pt')
