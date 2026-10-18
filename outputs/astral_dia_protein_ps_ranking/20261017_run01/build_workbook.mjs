import fs from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {Workbook,SpreadsheetFile} from '@oai/artifact-tool';

const directory=new URL('.',import.meta.url);
const r=JSON.parse(await fs.readFile(new URL('rankings.json',directory),'utf8'));
const workbook=Workbook.create();
const headers=['排名','ID（原Protein ID）','序列','得分（PS）','长度（aa）','Fragment标记','蛋白名称','长序列说明'];
const definitions=[
  ['前30名',r.main_top30,'PS候选蛋白前30名','从原报告主表1,130条蛋白记录中排序。',true,'top30_preview.png'],
  ['主表全部排名',r.groups.main,'原报告主表全部蛋白排名','原报告1,130条蛋白记录。相同序列保留各自ID和相同得分。',false,'main_preview.png'],
  ['同组成员排名',r.groups.group_member,'同组补充成员的PS排名','296条同组成员单独排名，不代表296次独立鉴定。',false,'group_preview.png']
];
for(const [name,records,title,description,isTop] of definitions){
  const s=workbook.worksheets.add(name);s.showGridLines=false;s.tabColor=isTop?'#274C77':'#69829D';
  const end=records.length+6;
  s.getRange(`A1:H${end+4}`).format.font={name:'Arial',size:11,color:'#1F2937'};
  s.getRange('A2').values=[[title]];s.getRange('A2').format.font={name:'Arial',size:15,bold:true,color:'#17324D'};
  s.getRange('A3').values=[[description+' 得分越低越优先。']];
  s.getRange('A4').values=[[isTop?`C0HKC5：主表排名 ${r.C0HKC5.rank}/1130，104 aa，PS得分 ${r.C0HKC5.score.toFixed(6)}。`:'使用数据库原序列，包括信号肽／Fragment记录；未剪切、补全或挑选片段。']];
  s.getRange('A3:H4').format.font={name:'Arial',size:10,color:'#596675'};
  s.getRange('A6:H6').values=[headers];
  s.getRange('A6:H6').format={fill:'#274C77',font:{name:'Arial',size:11,bold:true,color:'#FFFFFF'},horizontalAlignment:'center',verticalAlignment:'center',rowHeight:28};
  s.getRange(`A7:H${end}`).values=records.map(x=>[x.rank,x.id,x.sequence,x.score,x.length,x.fragment,x.name,x.context_over1022?'超过1,022 aa，编码上下文外推':'']);
  s.getRange(`A7:H${end}`).format.rowHeight=24;
  s.getRange(`A7:H${end}`).format.verticalAlignment='center';
  for(const col of ['A','D','E'])s.getRange(`${col}7:${col}${end}`).format.horizontalAlignment='right';
  for(const col of ['B','C','F','G','H'])s.getRange(`${col}7:${col}${end}`).format.horizontalAlignment='left';
  s.getRange(`D7:D${end}`).setNumberFormat('0.000000');
  s.getRange(`A7:A${end}`).setNumberFormat('0');s.getRange(`E7:E${end}`).setNumberFormat('0');
  const widths={A:9,B:23,C:80,D:18,E:13,F:42,G:48,H:42};
  for(const [col,width] of Object.entries(widths))s.getRange(`${col}1:${col}${end+4}`).format.columnWidth=width;
  if(isTop){
    s.getRange(`C7:C${end}`).format.wrapText=true;
    s.getRange(`F7:H${end}`).format.wrapText=true;
    records.forEach((x,i)=>s.getRange(`A${i+7}:H${i+7}`).format.rowHeight=Math.min(409,Math.max(36,Math.ceil(x.sequence.length/70)*14+10)));
  }
  const table=s.tables.add(`A6:H${end}`,true,isTop?'ProteinTop30':name==='主表全部排名'?'MainProteinRanking':'GroupMemberRanking');
  table.showFilterButton=true;s.freezePanes.freezeRows(6);s.freezePanes.freezeColumns(2);
  s.getRange(`A${end+2}`).values=[['来源：AstralDIA_protein_IDs_and_UniProt_sequences.xlsx。完整序列保存在单元格，可选中查看和复制。']];
  s.getRange(`A${end+3}`).values=[['固定ESM-MATERIAL-MAIN-100K-V1，三个种子平均，PS模拟代理分数。12肽任务向蛋白外推，不是实测吸附概率。']];
  s.getRange(`A${end+2}:H${end+3}`).format.font={name:'Arial',size:10,color:'#596675'};
}
workbook.recalculate();
console.log((await workbook.inspect({kind:'table',range:'前30名!A6:E8',include:'values',tableMaxRows:3,tableMaxCols:5,tableMaxCellChars:55,maxChars:1400})).ndjson);
console.log((await workbook.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!',options:{useRegex:true,maxResults:5},maxChars:500})).ndjson);
for(const [name,records,title,description,isTop,previewName] of definitions){
  const preview=await workbook.render({sheetName:name,range:isTop?'A1:H10':'A1:H12',scale:1,format:'png'});
  await fs.writeFile(new URL(previewName,directory),new Uint8Array(await preview.arrayBuffer()));
}
const output=await SpreadsheetFile.exportXlsx(workbook);
await output.save(fileURLToPath(new URL('AstralDIA_PS_protein_rankings.xlsx',directory)));
console.log('Exported protein rankings workbook');
