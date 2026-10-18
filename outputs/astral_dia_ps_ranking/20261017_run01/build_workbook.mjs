import fs from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {Workbook,SpreadsheetFile} from '@oai/artifact-tool';

const directory=new URL('.',import.meta.url);
const data=JSON.parse(await fs.readFile(new URL('rankings.json',directory),'utf8'));
const workbook=Workbook.create();
const headers=['排名','ID（原表肽段编号）','序列','得分（PS）','Protein ID'];

async function sheet(name,records,title,description,previewName){
  const s=workbook.worksheets.add(name);
  s.showGridLines=false;s.tabColor='#274C77';
  const end=6+records.length;
  s.getRange(`A1:E${end+4}`).format.font={name:'Arial',size:11,color:'#1F2937'};
  s.getRange('A2').values=[[title]];
  s.getRange('A2').format.font={name:'Arial',size:15,bold:true,color:'#17324D'};
  s.getRange('A3').values=[[description]];
  s.getRange('A4').values=[['得分越低越优先。得分为三种子平均的标准化模拟代理值，不是吸附概率。']];
  s.getRange('A3:E4').format.font={name:'Arial',size:10,color:'#596675'};
  s.getRange('A6:E6').values=[headers];
  s.getRange(`A7:E${end}`).values=records.map(r=>[r.rank,r.id,r.sequence,r.score,r.protein_id]);
  s.getRange('A6:E6').format={fill:'#274C77',font:{name:'Arial',size:11,bold:true,color:'#FFFFFF'},horizontalAlignment:'center',verticalAlignment:'center',rowHeight:28};
  s.getRange(`A7:E${end}`).format.rowHeight=25;
  s.getRange(`A7:E${end}`).format.verticalAlignment='center';
  s.getRange(`A7:A${end}`).format.horizontalAlignment='right';
  s.getRange(`B7:C${end}`).format.horizontalAlignment='left';
  s.getRange(`D7:D${end}`).format.horizontalAlignment='right';
  s.getRange(`E7:E${end}`).format.horizontalAlignment='left';
  s.getRange(`A7:A${end}`).setNumberFormat('0');
  s.getRange(`D7:D${end}`).setNumberFormat('0.000000');
  s.getRange(`A1:A${end+4}`).format.columnWidth=9;
  s.getRange(`B1:B${end+4}`).format.columnWidth=23;
  s.getRange(`C1:C${end+4}`).format.columnWidth=40;
  s.getRange(`D1:D${end+4}`).format.columnWidth=18;
  s.getRange(`E1:E${end+4}`).format.columnWidth=18;
  for(let row=7;row<=end;row++)if(row%2===0)s.getRange(`A${row}:E${row}`).format.fill='#F0F4F8';
  const table=s.tables.add(`A6:E${end}`,true,name==='前30名'?'Top30Peptides':'C0DetectedPeptides');
  table.showFilterButton=true;
  s.freezePanes.freezeRows(6);
  s.getRange(`A${end+2}`).values=[['来源：AstralDIA_all_detected_peptides.xlsx，去重序列清单。ID和蛋白归属沿用原表。']];
  s.getRange(`A${end+3}`).values=[['固定模型：ESM-MATERIAL-MAIN-100K-V1。按裸肽全序列评分，不包含修饰和电荷信息。']];
  s.getRange(`A${end+2}:E${end+3}`).format.font={name:'Arial',size:10,color:'#596675'};
  return {name,range:`A1:E${end+3}`,previewName};
}

const sheets=[];
sheets.push(await sheet('前30名',data.top30,'PS候选肽段前30名','共评分3,416条不同肽序列。按未舍入得分升序排列，完全同分时按原表ID排序。','top30_preview.png'));
const c0=data.all_rankings.filter(r=>r.protein_id.split(/[;,]/).some(p=>p.trim()==='C0HKC5'));
sheets.push(await sheet('C0HKC5检测肽段',c0,'C0HKC5的三条检测肽段','排名对应全部3,416条肽序列。下列为原表检出的片段，不是104 aa参考蛋白序列。','c0_preview.png'));
workbook.recalculate();
const check=await workbook.inspect({kind:'table',range:'前30名!A6:E10',include:'values',tableMaxRows:5,tableMaxCols:5,maxChars:2000});
console.log(check.ndjson);
const errors=await workbook.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!',options:{useRegex:true,maxResults:10},maxChars:1000});
console.log(errors.ndjson);
for(const view of sheets){
  const preview=await workbook.render({sheetName:view.name,range:view.range,scale:1,format:'png'});
  await fs.writeFile(new URL(view.previewName,directory),new Uint8Array(await preview.arrayBuffer()));
}
const output=await SpreadsheetFile.exportXlsx(workbook);
await output.save(fileURLToPath(new URL('AstralDIA_PS_top30_peptides.xlsx',directory)));
console.log('Exported AstralDIA_PS_top30_peptides.xlsx');
