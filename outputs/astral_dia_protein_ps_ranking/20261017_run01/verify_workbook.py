from pathlib import Path
import json,hashlib
import openpyxl

run=Path(__file__).parent
result=json.loads((run/'rankings.json').read_text(encoding='utf-8'))
path=run/'AstralDIA_PS_protein_rankings.xlsx'
book=openpyxl.load_workbook(path,read_only=True,data_only=True)
for name,records in [('前30名',result['main_top30']),('主表全部排名',result['groups']['main']),('同组成员排名',result['groups']['group_member'])]:
    assert len(records)in(30,1130,296)
    rows=list(book[name].iter_rows(min_row=7,max_row=6+len(records),max_col=8,values_only=True))
    assert len(rows)==len(records)
    for actual,expected in zip(rows,records):
        assert actual[:3]==(expected['rank'],expected['id'],expected['sequence'])
        assert abs(actual[3]-expected['score'])<1e-12 and actual[4]==expected['length']
        assert actual[5]==expected['fragment'] and actual[6]==expected['name']
        assert bool(actual[7])==expected['context_over1022']
    assert all(rows[i][3]<=rows[i+1][3]for i in range(len(rows)-1))
c0=result['C0HKC5'];row=7+c0['rank']-1
assert book['主表全部排名'].cell(row,2).value=='C0HKC5'
assert len(book['主表全部排名'].cell(row,3).value)==104
check=dict(status='PASS',sheets=3,ranked_records=1426,top30_records=30,C0_rank=c0['rank'],
    output_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),full_sequence_ID_score_and_context_flags_verified=True)
with(run/'workbook_verification.json').open('x',encoding='utf-8')as f:json.dump(check,f,indent=2)
print(json.dumps(check))
