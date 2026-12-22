"""Write the displayed numeric data for Tables 1 to 6 and Tables A1 to A11."""
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import csv
root=Path(__file__).resolve().parents[1]
def rows(k):
 with (root/(k+'.csv')).open(encoding='utf-8-sig',newline='') as stream:
  return [r for r in csv.reader(stream) if r][1:]
def db(k):
 with (root/(k+'.csv')).open(encoding='utf-8-sig',newline='') as stream:
  return list(csv.DictReader(stream))
def number(x):
 if str(x).startswith('$<'):return '<0.001'
 if isinstance(x,str) and x.startswith('<'):return x
 return ('%.3f'%float(x)).replace('-','−').replace('−0.000','0.000')
def prob(x):
 return '<0.001' if str(x).startswith('$<') or float(x)<.001 else number(x)
def count(x):return f'{int(x):,}'
def indices(seq,cols,normal=(),ints=(),ps=()):
 return [[r[j] if j in normal else count(r[j]) if j in ints else prob(r[j]) if j in ps else number(r[j]) for j in cols] for r in seq]
def vals(r,fields):return [number(r[j]) for j in fields.split()]

data_cells=[]
def table(caption):
 global identifier,part
 identifier=caption.split('.')[0]
 part=''
def panel(label):
 global part
 part=label
def grid(head,values):
 headers=head.replace('@','').replace('\n',' ').replace('\\Delta','Δ').replace('\\hat\\alpha','α̂').replace('\\hat\\beta','β̂').replace('\\bar{X}^1','X̄¹').split('|')
 for j,row in enumerate(values,1):
  assert len(headers)==len(row)
  for i,(title,x) in enumerate(zip(headers,row),1):
   data_cells.append([identifier,part,j,i,title,x])

table('Table 1. Freight quotations and delivery months by market')
r = rows('ae/coverage')
assert [sum((int(s[j]) for s in r)) for j in range(2, 7)] == [1690, 1718, 437, 407, 404]
grid('Market|Tariff|@N_1@|@N_3@|@K_1@|@K_3@|Paired|Median' + '\n@F_1@|Median\n@F_3@', indices(r, range(9), {0}, set(range(2, 7))))
table('Table 2. Forward price calibration and the information in empty barge movements')
r = rows('ae/price')
panel('A. Regression of the delivery spot price on the quoted forward price')
grid('Sample|@h@|@N@|@\\hat\\alpha@|@\\hat\\beta@|@p_F@', indices(r, range(6), {0}, {1, 2}, {5}))
panel('B. Movement coefficients and the joint test conditional on quoted prices')
grid('Sample|@h@|Ark|Miss|Ohio|@R_p^2@ (%)|@p_Z@', indices(r, [0, 1, 6, 7, 8, 9, 10], {0}, {1}, {10}))
table('Table 3. Changes in forecast loss and the allocation of switches')
r = rows('ae/loss')
panel('A. Forecast loss and the 95% interval for the change in mean absolute error')
grid('Model|Fit|@h@|ΔMAE|Lower|Upper|ΔMSE', indices(r, range(7), {0, 1}, {2}))
panel('B. Booking frequency, choice of dates and excess cost over forward booking')
grid('Model|Fit|@h@|@M@|@T@|@\\Delta@|@\\bar{X}^1@', indices(r, [0, 1, 2, 7, 8, 9, 10], {0, 1}, {2}))
table('Table 4. Mean procurement costs with and without traffic counts')
r = rows('revision/costs')
panel('A. Costs per short ton and the 95% interval for their difference')
grid('Sample|@h@|Model|Base|Counts|@\\Delta@|Lower|Upper', indices(r, range(8), {0, 2}, {1}))
panel('B. Cost with counts less the cost of each purchasing benchmark')
grid('Sample|@h@|Model|Forward booking|Seasonal rule', indices(r, [0, 1, 2, 8, 9], {0, 2}, {1}))
table('Table 5. Changes in purchasing instructions after adding traffic counts')
r = rows('revision/switch')
panel('A. Changes by direction and number of cost reductions')
grid('Sample|@h@|Model|Changes|Wins|To book|To wait', indices(r, range(7), {0, 2}, set([1, 3, 4, 5, 6])))
panel('B. Cost contributions per eligible short ton and net cost per change')
grid('Sample|@h@|Model|Book effect|Wait effect|Per change', indices(r, [0, 1, 2, 7, 8, 9], {0, 2}, {1}))
table('Table 6. Changes in cost for the same markets and delivery months')
r = rows('revision/match')
for desc, first in [('A. Gradient boosting', 2), ('B. Ridge regression', 6)]:
    panel(desc)
    grid('Market|Pairs|@D_1@|@D_3@|@G@|@G_{-m}@', indices(r, [0, 1, *range(first, first + 4)], {0}, {1}))

family = {'hgb': 'Boost', 'ridge': 'Ridge', 'ols': 'OLS'}
markets = [r[0] for r in rows('ae/coverage')]
table('Table A1. Comparison of published rates and downloaded tariff percentages')
pub = defaultdict(list)
for r in db('revision/published_quotes'):
    date = datetime.strptime(r['issue'], 'GTR%m%d%Y.pdf')
    pub[date].append(r)
assert len(pub) == 8
dataset = []
for dt, rr in sorted(pub.items()):
    differences = [abs(float(r['difference'])) for r in rr if r['difference']]
    assert len(rr) == 18 and len({(r['location'], r['horizon']) for r in rr}) == 18
    assert all((bool(r['printed']) == bool(r['raw']) == bool(r['difference']) for r in rr))
    assert max(differences) <= 0.5 and len({(r['date'], r['page']) for r in rr}) == 1
    dataset.append([dt.strftime('%d %b %Y').lstrip('0'), datetime.fromisoformat(rr[0]['date']).strftime('%d %b %Y').lstrip('0'), rr[0]['page'], str(len(differences)), str(18 - len(differences)), number(max(differences))])
assert sum((int(r[3]) for r in dataset)) == 131
grid('Issue date|Quote date|Page|Priced|Missing|Max. abs. gap', dataset)
table('Table A2. Publication lags and the joint test of residual price information')
tests = {(r['signal'], r['release'], r['h'], r['lag']): r for r in db('ae/price_tests') if r['sample'] == 'test'}
for signal, pt in [('anomaly13', 'A. Deviations from the preceding 13 log counts'), ('log', 'B. Log counts in levels')]:
    panel(pt + ' with three or six monthly lags')
    data = []
    for delay in ['5', '12', '19']:
        for h in ['1', '3']:
            r, s = [tests[signal, delay, h, lag] for lag in ['3', '6']]
            assert abs(float(r['partial']) - float(s['partial'])) < 1e-09
            data.append([delay, h, count(r['n']), number(float(r['partial']) * 100), number(r['w']), prob(r['p']), number(s['w']), prob(s['p'])])
    grid('Days|@h@|@N@|@R_p^2@ (%)|@W_3@|@p_3@|@W_6@|@p_6@', data)
table('Table A3. Mean absolute forecast errors and changes in expenditure')
panel('Errors in dollars per short ton and 95% intervals for changes in cost')
modes = {'Linear': 'linear', 'Primary': 'pooled', 'Ratio cost': 'cost_basis', 'Dollar fixed': 'fixed_spread', 'Dollar cost': 'spread'}
fits = {(family[r['family']], r['mode'], r['h']): r for r in db('ae/effects')}
data = []
for rec in rows('ae/loss'):
    model, fit, h = rec[:3]
    r = fits[model, modes[fit], h]
    assert all((abs(float(rec[j]) - float(r[key])) < 1e-08 for j, key in [(3, 'mae'), (4, 'mae_3_lo'), (5, 'mae_3_hi'), (6, 'mse'), (7, 'mix'), (8, 'placement'), (9, 'delta'), (10, 'xfull')]))
    data.append([model, fit, h, *vals(r, 'maebase maefull delta delta_3_lo delta_3_hi')])
grid('Model|Fit|@h@|Base|Counts|@\\Delta@|Lower|Upper', data)
table('Table A4. Cost of switching frequency and date selection under resampling')
panel('Block intervals and ranges after omitting one delivery month at a time')
decomp = {(r['family'], r['h'], r['part'], r['block']): r for r in db('ae/allocation') if r['mode'] == 'pooled'}
data = []
for f in ['hgb', 'ridge']:
    for h in ['1', '3']:
        for part, sym in [('mix', 'M'), ('placement', 'T')]:
            a, b = [decomp[f, h, part, k] for k in ['3', '6']]
            assert all((a[fld] == b[fld] for fld in ['observed', 'omit_min', 'omit_max']))
            data.append([family[f], h, sym, *vals(a, 'observed lo hi'), *vals(b, 'lo hi'), *vals(a, 'omit_min omit_max')])
grid('Model|@h@|Term|Value|3 mo\nlow|3 mo\nhigh|6 mo\nlow|6 mo\nhigh|Omit\nmin.|Omit\nmax.', data)
table('Table A5. Costs of the primary rules relative to forward and seasonal booking')
comps = {(r['region'], r['model'], r['h']): r for r in db('revision/comparison') if r['mode'] == 'pooled'}
for h, pt in [('1', 'A. One month'), ('3', 'B. Three months')]:
    panel(pt + ' ahead, excess costs relative to each benchmark')
    data = []
    for market in markets:
        a, b = [comps[market, f, h] for f in ['hgb', 'ridge']]
        assert all((a[k] == b[k] for k in ['forward', 'seasonal', 'n']))
        for r in [a, b]:
            for bench, diff in [('forward', 'vs_forward'), ('seasonal', 'vs_season')]:
                assert abs(float(r['cfull']) - float(r[bench]) - float(r[diff])) < 1e-08
        data.append([market, *vals(a, 'forward seasonal vs_forward vs_season'), *vals(b, 'vs_forward vs_season')])
    grid('Market|Forward|Seasonal|Boost vs\nforward|Boost vs\nseasonal|Ridge vs\nforward|Ridge vs\nseasonal', data)
table('Table A6. Cost ranges when both decisions share a weekly delivery price')
settle = {(r['model'], r['region']): r for r in db('revision/settlement') if r['mode'] == 'pooled'}
for f, pt in [('hgb', 'A. Gradient boosting'), ('ridge', 'B. Ridge regression')]:
    panel(pt)
    data = []
    for m in markets + ['ALL']:
        r = settle[f, m]
        for k in ['one', 'three', 'gap']:
            assert float(r[k + '_lo']) <= float(r[k]) + 1e-08 and float(r[k]) <= float(r[k + '_hi']) + 1e-08
        data.append(['Six markets' if m == 'ALL' else m, *vals(r, 'one_lo one_hi three_lo three_hi gap_lo gap_hi')])
    grid('Market|@D_1@ low|@D_1@ high|@D_3@ low|@D_3@ high|@G@ low|@G@ high', data)
table('Table A7. Matched horizon differences by model specification')
for f, pt in [('Boost', 'A. Gradient boosting'), ('Ridge', 'B. Ridge regression')]:
    panel(pt)
    data = indices([r for r in rows('revision/spec') if r[0] == f], range(1, 9), {1})
    grid('Specification|@D_1@|@D_3@|@G@|Block\nlow|Block\nhigh|Price\nlow|Price\nhigh', data)
table('Table A8. Sensitivity of weekly cost changes to timing and market coverage')
for start, pt, h in [(1, 'A. One month before delivery', '1'), (5, 'B. Three months before delivery', '3')]:
    panel(pt)
    data = indices(rows('revision/checks'), [0, *range(start, start + 4)], {0}, {start})
    grid('Comparison|@N_' + h + '@|@\\Delta_' + h + '@|Lower|Upper', data)
table('Table A9. Lower Ohio tariff and estimation sample with fixed evaluation markets')
records = db('revision/market_definition')
for pick, pt in [('common six', 'A. Evaluation in the six common markets'), ('St. Louis', 'B. Evaluation in St. Louis')]:
    panel(pt)
    data = []
    for key, label in [('v1', 'Seven, $4.460'), ('corrected', 'Seven, $4.040'), ('v2', 'Six, no Lower Ohio')]:
        for r in sorted((r for r in records if r['scoring'] == pick and r['training'] == key), key=lambda r: (r['family'], r['h'])):
            data.append([label, family[r['family']], r['h'], count(r['n']), *vals(r, 'change lo hi')])
    grid('Estimation sample|Model|@h@|@N@|@\\Delta@|Lower|Upper', data)
table('Table A10. Certainty equivalent excess costs relative to forward booking')
rr = db('ae/risk')
for f, pt in [('hgb', 'A. Gradient boosting'), ('ridge', 'B. Ridge regression')]:
    panel(pt + ' with 95% intervals for the effect of adding counts')
    data = [[r['h'], *vals(r, 'a base full diff delta_3_lo delta_3_hi')] for r in rr if r['mode'] == 'pooled' and r['sample'] == 'test' and (r['family'] == f)]
    assert len(data) == 10
    grid('@h@|@a@|Base|Counts|Difference|Lower|Upper', data)
table('Table A11. Three-month ridge forecasts selected by cost on the relative spread')
for pick, pt in [('test', 'A. All eligible deliveries'), ('dropOct', 'B. Deliveries other than October 2022')]:
    panel(pt)
    data = [vals(r, 'a base full xfull_3_lo xfull_3_hi diff delta_3_lo delta_3_hi') for r in rr if r['mode'] == 'cost_basis' and r['sample'] == pick and (r['family'] == 'ridge') and (r['h'] == '3')]
    assert len(data) == 5 and float(data[0][2].replace('−', '-')) < 0 < float(data[0][5])
    grid('@a@|Base|Counts|Counts\nlow|Counts\nhigh|Change|Change\nlow|Change\nhigh', data)

assert len(set(c[0] for c in data_cells))==17
out=root/'submission'
out.mkdir(exist_ok=True)
with (out/'tables.csv').open('w',encoding='utf-8-sig',newline='') as stream:
 writer=csv.writer(stream)
 writer.writerow(['table','panel','row','column','heading','value'])
 writer.writerows(data_cells)
print(len(data_cells),'displayed data cells in 17 tables.')
