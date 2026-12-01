import csv
import io
import json
from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog,QDialogButtonBox,QVBoxLayout,QHBoxLayout,QWidget,QLabel,
    QLineEdit,QPlainTextEdit,QListWidget,QListWidgetItem,QSplitter,QTabWidget,QMessageBox,QFileDialog)
from widgets import (box,label,mono,rule,button,combo,table,rows,number,font)
from project_data import tail
from structures import inside
from desktop_export import export_candidate

STRATEGY={'agent':'Agent','fixed':'固定策略','rule':'规则策略','probe':'探针','sequence':'CPU 序列'}
STATES={'succeeded':'成功','valid':'有效','failed':'失败','running':'运行中','completed':'已完成','cancelled':'已停止','stopping':'停止中','interrupted':'已中断','partial':'部分完成','sequence_only':'已生成序列','not_requested':'未申请预测'}

def save_text(parent,name,data,kind):
    path,_=QFileDialog.getSaveFileName(parent,"导出文件",name,kind)
    if path:Path(path).write_text(data,encoding="utf-8-sig" if name.endswith('.csv') else "utf-8")
    return path

def export_csv(parent,name,items,columns):
    b=io.StringIO();w=csv.DictWriter(b,fieldnames=columns,extrasaction='ignore');w.writeheader()
    for item in items:w.writerow({k:("'"+v if isinstance(v,str) and v[:1] in ('=','+','@') else v) for k,v in item.items()})
    return save_text(parent,name,b.getvalue(),"CSV (*.csv)")

from glass_ui import GlassDialog,card

def dialog(parent,title,w=600,h=460):
    d=GlassDialog(parent);d.setWindowTitle(title);d.resize(w,h);outer=QVBoxLayout(d);outer.setContentsMargins(9,9,9,9)
    pane,l=card(True,(18,15,18,16),10);outer.addWidget(pane);return d,l

def description(layout,title,subtitle=""):
    layout.addWidget(label(title,"SectionTitle"))
    if subtitle:layout.addWidget(label(subtitle,"Muted"))

def detail(parent,title,metadata,body,actions=()):
    d,l=dialog(parent,title,620,430);description(l,title,metadata)
    view=QPlainTextEdit();view.setReadOnly(True);view.setPlainText(body);view.setFont(font("Consolas",13));l.addWidget(view,1)
    line,hl=box(gap=8);hl.addStretch()
    for name,act in actions:
        def perform(fn=act):d.accept();fn()
        hl.addWidget(button(name,perform,"Secondary"))
    hl.addWidget(button("关闭",d.accept,"Primary"));l.addWidget(line);d.exec()

class Pages:
    def __init__(self,win):
        self.w=win;self.signature={};self.snapshot={};self.jobs=[];self.current_log=None
        self.agent,self.al=self.base("Agent 控制台")
        self.tool_state=label("","Muted");self.al.addWidget(self.tool_state)
        self.tabs=QTabWidget();self.al.addWidget(self.tabs,1)
        self.task_table=table(["设计","状态","进度 / 结果","启动时间"]);self.tabs.addTab(self.task_table,"工作台任务")
        self.decisions=table(["实验","骨架","策略","种子","轮次","动作","回退"]);self.tabs.addTab(self.decisions,"决策轨迹")
        self.configs=table(["配置","实验标识","轮次","生成 / 轮","预测 / 轮","种子"]);self.tabs.addTab(self.configs,"实验配置")
        self.ag_note=label("","Muted");self.al.addWidget(self.ag_note)
        action,bar=box(gap=7);bar.addWidget(button("查看详情",self.agent_detail,"Secondary","FileText"));self.cancel_btn=button("停止选中任务",self.cancel,"Secondary","Square");bar.addWidget(self.cancel_btn)
        self.view_run=button("查看本次候选",self.show_job_candidates,"Secondary","FlaskConical");bar.addWidget(self.view_run)
        bar.addStretch();bar.addWidget(button("新建设计",self.w.new_design,"Primary","Play"));self.al.addWidget(action)
        self.tabs.currentChanged.connect(self.job_actions);self.task_table.itemSelectionChanged.connect(self.job_actions)
        self.decisions.cellDoubleClicked.connect(lambda *_:self.agent_detail());self.task_table.cellDoubleClicked.connect(lambda *_:self.agent_detail())
        self.candidates,self.cl=self.base("候选库")
        filters,fl=card(False,(9,7,9,8),10);self.query=QLineEdit();self.query.setPlaceholderText("搜索候选编号、骨架或动作");self.query.setClearButtonEnabled(True)
        self.strategy=combo();self.strategy.addItem("全部策略","")
        for k,v in STRATEGY.items():self.strategy.addItem(v,k)
        self.runs=combo();self.runs.addItem("全部实验","");fl.addWidget(self.query,2);fl.addWidget(self.strategy,1);fl.addWidget(self.runs,2)
        self.cl.addWidget(filters);self.c_table=table(["候选","骨架","策略","种子 / 轮次","MPNN ↓","Q ↑","接触 F1","评估状态"]);self.cl.addWidget(self.c_table,1)
        self.cnote=label("","Muted");self.cl.addWidget(self.cnote)
        bar,bl=box(gap=8);bl.addWidget(button("候选详情",self.c_detail,"Secondary","FlaskConical"));self.view_candidate=button("查看预测结构",self.c_scene,"Secondary","Box");bl.addWidget(self.view_candidate);bl.addStretch();bl.addWidget(button("导出筛选结果",self.c_export,"TextButton"));self.zip_candidate=button("导出设计包",self.c_zip,"Primary","Download");bl.addWidget(self.zip_candidate);self.cl.addWidget(bar)
        self.c_table.itemSelectionChanged.connect(self.candidate_actions)
        self.query.textChanged.connect(self.draw_candidates);self.strategy.currentIndexChanged.connect(self.draw_candidates);self.runs.currentIndexChanged.connect(self.draw_candidates)
        self.c_table.cellDoubleClicked.connect(lambda *_:self.c_detail())
        self.compare,self.bl=self.base("对照分析")
        keyrow,kl=box(gap=9);kl.addWidget(label("策略比较","Section"));self.compare_group=combo();kl.addStretch();kl.addWidget(self.compare_group)
        self.bl.addWidget(keyrow);self.strat_table=table(["策略","已生成","含 Q 评分","最佳 Q","最佳候选"]);self.strat_table.setMaximumHeight(156);self.bl.addWidget(self.strat_table)
        self.bl.addWidget(label("实验晶体参考","Section"));self.crystals=table(["设计","PDB","接触 F1","RMSD B / Å","映射接触数"]);self.bl.addWidget(self.crystals,1)
        end,el=box(gap=8);el.addWidget(button("打开晶体坐标",self.crystal_scene,"Secondary","Box"));el.addWidget(button("导出晶体对照",self.crystal_export,"Secondary","Download"))
        el.addStretch();el.addWidget(button("补充结果",self.evidence,"TextButton","FileText"));self.bl.addWidget(end)
        self.crystals.cellDoubleClicked.connect(lambda *_:self.crystal_scene());self.compare_group.currentIndexChanged.connect(self.draw_compare)
        self.logs,self.ll=self.base("运行日志")
        sp=QSplitter();sp.setHandleWidth(1);self.loglist=QListWidget();self.output=QPlainTextEdit();self.output.setReadOnly(True);self.output.setFont(font("Consolas",13))
        sp.addWidget(self.loglist);sp.addWidget(self.output);sp.setSizes([250,620]);self.ll.addWidget(sp,1)
        from widgets import SwitchRow
        logbar,lg=box(gap=7);self.follow=SwitchRow("跟随新输出");self.follow.setFixedWidth(146);self.follow.setChecked(True);lg.addWidget(self.follow);lg.addStretch()
        lg.addWidget(button("复制日志",self.copy_log,"Secondary","Copy"));self.ll.addWidget(logbar)
        self.loglist.currentRowChanged.connect(self.read_log)

    def base(self,title,sub=""):
        w,l=card(True,(24,19,24,19),11);description(l,title,sub);return w,l

    def update(self,snapshot,jobs):
        self.snapshot=snapshot;self.jobs=jobs
        fields=(snapshot['decisions'],jobs,snapshot['tools'],snapshot['configs'],snapshot['candidates'],snapshot['crystals'],snapshot['logs'])
        sig=[json.dumps(value,sort_keys=True,default=str) for value in fields]
        if sig[:4]!=self.signature.get('a'):
            self.signature['a']=sig[:4];ds=snapshot['decisions']
            rows(self.decisions,[[d['run'],d['scaffold'],STRATEGY.get(d['strategy'],d['strategy']),d['seed'],d['round'],(d.get('action') or {}).get('name','等待决策'),"是" if d.get('fallback') else "否" if d.get('fallback') is not None else '—'] for d in ds])
            rows(self.task_table,[[j['label'],STATES.get(j['status'],j['status']),j.get('progress') or (f"序列 {j['generated']}/{j['expected_sequences']} · 评分 {j['scored']}/{j['expected_scores']}"+(f" · 回退 {j['fallbacks']} 次" if j.get('fallbacks') else "") if 'generated' in j else j.get('error','—')),j['created'][:19].replace('T',' ')+' UTC'] for j in jobs])
            if jobs and self.task_table.currentRow()<0:self.task_table.selectRow(0)
            self.job_actions()
            rows(self.configs,[[c.get('label'),c.get('experiment_id'),c.get('rounds'),c.get('generated_per_round'),c.get('predicted_per_round'),c.get('seeds')] for c in snapshot['configs']])
            self.tool_state.setText("    /    ".join(t['name']+"  "+("就绪" if t['ready'] else "未就绪") for t in snapshot['tools']))
            self.ag_note.setText(f"{len(ds)} 条决策  ·  {len(jobs)} 项任务")
        if sig[4:6]!=self.signature.get('c'):
            self.signature['c']=sig[4:6];names={j["id"]:j["label"]+" · "+j["id"] for j in jobs}
            self.choices(self.runs,[("全部实验","")]+[(names.get(k,"归档 · "+k),k) for k in sorted({r['run'] for r in snapshot['candidates']})])
            comparison=sorted({(r['run'],r.get('scaffold',''),str(r.get('seed',''))) for r in snapshot['candidates'] if r.get('strategy') in ('fixed','rule','agent')})
            self.choices(self.compare_group,[(" / ".join(k),k) for k in comparison] or [("等待同条件记录",None)])
            self.draw_candidates();self.draw_compare()
            rows(self.crystals,[[c['design_id'],c['pdb'],number(c.get('contact_f1')),number(c.get('rmsd_b_angstrom'),2),c.get('target_contacts_mapped')] for c in snapshot['crystals']])
        if sig[6]!=self.signature.get('l') or sig[1]!=self.signature.get('lj'):
            self.signature['l']=sig[6];self.signature['lj']=sig[1]
            old=self.current_log
            entries=[(j['id'],j['label']+" · "+j['id'],self.w.jobs.folder/j['id']/'output.log') for j in jobs]
            entries += [(x['key'],x['name'],inside(self.w.project.base_for(x),x['name'])) for x in snapshot['logs']]
            self.loglist.blockSignals(True);self.loglist.clear()
            for key,name,path in entries:
                item=QListWidgetItem(name.split('/')[-1]);item.setToolTip(name);item.setData(Qt.ItemDataRole.UserRole,(key,str(path)));self.loglist.addItem(item)
            select=next((i for i,x in enumerate(entries) if x[0]==old),0)
            if entries:self.loglist.setCurrentRow(select)
            self.loglist.blockSignals(False)
        if self.w.page_idx==4 and self.follow.isChecked():self.read_log()

    def choices(self,c,options):
        old=c.currentData();c.blockSignals(True);c.clear()
        for label_,v in options:c.addItem(label_,v)
        idx=c.findData(old);c.setCurrentIndex(max(0,idx));c.blockSignals(False)
    def draw_candidates(self,*_):
        q=self.query.text().lower().strip();s=self.strategy.currentData();run=self.runs.currentData()
        self.filtered=[r for r in self.snapshot.get('candidates',[]) if (not s or r.get('strategy')==s) and (not run or r.get('run')==run) and (not q or q in ' '.join(str(r.get(k,'')) for k in ('candidate_id','scaffold','action')).lower())]
        self.filtered.sort(key=lambda x:(x.get('q') is None,-(x.get('q') or 0),x['mpnn_score'] if x.get('mpnn_score') is not None else float('inf')))
        rows(self.c_table,[[r.get('candidate_id'),r.get('scaffold'),STRATEGY.get(r.get('strategy'),r.get('strategy')),f"{r.get('seed','—')} / {r.get('round','—')}",number(r.get('mpnn_score')),number(r.get('q')),number(r.get('contact_f1')),STATES.get(r.get('evaluation_status'),r.get('evaluation_status') or r.get('prediction_status') or r.get('generation_status') or "待评估")] for r in self.filtered])
        if self.filtered and self.c_table.currentRow()<0:self.c_table.selectRow(0)
        self.candidate_actions()
        self.cnote.setText(f"{len(self.filtered)} 条记录")
    def selected_candidate(self):
        i=self.c_table.currentRow()
        if 0<=i<len(self.filtered):return self.filtered[i]
        self.w.notify("请先选择候选记录")
    def c_detail(self):
        r=self.selected_candidate()
        if not r:return
        keys=['q','contact_f1','interface_iptm','plddt','rmsd_b_angstrom','mpnn_score','action','sequences']
        actions=[]
        if r.get('view'):actions.append(("打开预测结构",lambda:self.w.open_scene(r['view'])))
        if r.get('sequences'):actions.append(("导出 FASTA",lambda:save_text(self.w,r['candidate_id']+'.fasta',''.join(f">{r['candidate_id']} component_{k}\n{v}\n" for k,v in r['sequences'].items()),"FASTA (*.fasta)")))
        detail(self.w,r.get('candidate_id') or "候选",r['run']+"  /  "+str(r.get('scaffold','')),json.dumps({k:r[k] for k in keys if k in r},ensure_ascii=False,indent=2),actions)
    def c_scene(self):
        r=self.selected_candidate()
        if r and r.get('view'):self.w.open_scene(r['view'])
        elif r:self.w.notify("该候选的预测坐标尚未写入")
    def candidate_actions(self):
        i=self.c_table.currentRow();rs=getattr(self,'filtered',[])
        r=rs[i] if 0<=i<len(rs) else {}
        self.view_candidate.setEnabled(bool(r.get('view')))
        self.zip_candidate.setEnabled(bool(r.get('sequences')))
    def c_export(self):export_csv(self.w,'MaterialLoop-candidates.csv',self.filtered,['run','candidate_id','scaffold','strategy','seed','round','mpnn_score','q','contact_f1','interface_iptm','rmsd_b_angstrom','evaluation_status'])
    def c_zip(self):
        r=self.selected_candidate()
        if not r:return
        path,_=QFileDialog.getSaveFileName(self.w,"导出设计包",f"{r['scaffold']}-{r['candidate_id']}.zip","设计成果 (*.zip)")
        if not path:return
        try:export_candidate(self.w.project,r,path)
        except (OSError,ValueError) as exc:QMessageBox.warning(self.w,"导出失败",str(exc));return
        self.w.notify("已导出设计包 · "+path)
    def current_job(self):
        i=self.task_table.currentRow()
        if self.tabs.currentWidget() is self.task_table and 0<=i<len(self.jobs):return self.jobs[i]
        return next((j for j in self.jobs if j["id"]==self.w.active_design),self.jobs[0] if self.jobs else None)
    def job_actions(self,*_):
        j=self.current_job()
        self.view_run.setEnabled(bool(j))
        self.cancel_btn.setEnabled(bool(j and j["status"]=="running" and self.tabs.currentWidget() is self.task_table))
    def show_job_candidates(self):
        j=self.current_job()
        if not j:return
        uid=j["id"]
        if self.runs.findData(uid)<0:
            self.w.notify("本次设计尚无候选。双击任务可查看运行日志。");return
        self.query.clear();self.strategy.setCurrentIndex(0);self.runs.setCurrentIndex(self.runs.findData(uid));self.w.go(2)
    def draw_compare(self,*_):
        selected=self.compare_group.currentData()
        subset=[r for r in self.snapshot.get('candidates',[]) if selected and (r['run'],r.get('scaffold',''),str(r.get('seed','')))==tuple(selected)]
        out=[]
        for s in ('agent','rule','fixed'):
            rs=[r for r in subset if r.get('strategy')==s];scored=[r for r in rs if r.get('q') is not None];best=max(scored,key=lambda x:x['q']) if scored else {}
            out.append((STRATEGY[s],len(rs),len(scored),number(best.get('q')),best.get('candidate_id')))
        rows(self.strat_table,out)
    def crystal_scene(self):
        i=self.crystals.currentRow()
        if i>=0:self.w.open_scene("crystal."+self.snapshot['crystals'][i]['pdb'])
        else:self.w.notify("请先选择一项晶体对照")
    def crystal_export(self):export_csv(self.w,'crystal-reference.csv',self.snapshot['crystals'],['design_id','pdb','contact_f1','contact_precision','contact_recall','rmsd_b_angstrom','target_contacts_mapped'])
    def evidence(self):
        d,l=dialog(self.w,"公开案例与候选复核",735,500);description(l,"公开案例与候选复核")
        tabs=QTabWidget();l.addWidget(tabs,1);items=[]
        for name,k in (("公开案例","public"),("候选复核","review")):
            recs=self.snapshot.get(k,[]);t=table(["设计 / 候选","来源","Q","接触 F1","RMSD B / Å"])
            rows(t,[[r.get('design_id') or r.get('candidate_id'),r.get('kind') or r.get('strategy'),number(r.get('q')),number(r.get('contact_f1')),number(r.get('rmsd_b_angstrom'),2)] for r in recs])
            tabs.addTab(t,f"{name}  {len(recs)}");items.append((t,recs))
        def open_selected():
            t,recs=items[tabs.currentIndex()];i=t.currentRow()
            if 0<=i<len(recs) and recs[i].get('view'):d.accept();self.w.open_scene(recs[i]['view'])
        for t,_ in items:t.cellDoubleClicked.connect(lambda *_:open_selected())
        end,el=box(gap=8);el.addWidget(button("打开坐标",open_selected,"Secondary","Box"));el.addStretch()
        el.addWidget(button("导出此表 JSON",lambda:save_text(d,"MaterialLoop-evidence.json",json.dumps(items[tabs.currentIndex()][1],ensure_ascii=False,indent=2),"JSON (*.json)"),"Secondary","Download"));el.addWidget(button("关闭",d.accept));l.addWidget(end);d.exec()
    def read_log(self,*_):
        item=self.loglist.currentItem()
        if not item:
            self.current_log=None
            self.output.clear()
            self.output.setPlaceholderText("暂无日志")
            return
        self.current_log,path=item.data(Qt.ItemDataRole.UserRole)
        try:s=tail(Path(path)) or "日志文件当前为空。"
        except OSError:s="日志尚未写入。"
        if self.output.toPlainText()!=s:
            bar=self.output.verticalScrollBar();old=bar.value();self.output.setPlainText(s)
            bar.setValue(bar.maximum() if self.follow.isChecked() else old)
    def copy_log(self):
        from PySide6.QtWidgets import QApplication
        QApplication.clipboard().setText(self.output.toPlainText());self.w.notify("已复制日志")
    def agent_detail(self):
        if self.tabs.currentWidget() is self.task_table:
            i=self.task_table.currentRow()
            if i<0:self.w.notify("请先选择工作台任务");return
            j=self.jobs[i];path=self.w.jobs.folder/j['id']/'output.log'
            detail(self.w,j['label'],j['id'],tail(path) if path.exists() else "等待日志");return
        if self.tabs.currentWidget() is self.configs:
            i=self.configs.currentRow()
            if i<0:self.w.notify("请先选择配置");return
            c=self.snapshot['configs'][i];path=self.w.project.root/'configs'/(c['label']+'.yaml')
            detail(self.w,"实验配置",str(path.name),path.read_text(encoding="utf-8"));return
        i=self.decisions.currentRow()
        if i<0:self.w.notify("没有选中的决策记录");return
        r=self.snapshot['decisions'][i];detail(self.w,"决策记录",r['run'],json.dumps(r,indent=2,ensure_ascii=False))
    def tasks(self):
        if not self.snapshot:return
        d,l=dialog(self.w,"运行项目任务",620,490);description(l,"运行项目任务")
        ls=QListWidget();l.addWidget(ls,1)
        for s in self.snapshot['stages']:
            it=QListWidgetItem(f"{s['label']}    ·    {s['device']}     {s['reason'] or s['details']}");it.setData(Qt.ItemDataRole.UserRole,s)
            if s['reason']:it.setFlags(it.flags()&~Qt.ItemFlag.ItemIsEnabled)
            ls.addItem(it)
        info=label("","Muted");info.setWordWrap(True);l.addWidget(info)
        def changed():
            s=ls.currentItem().data(Qt.ItemDataRole.UserRole) if ls.currentItem() else None
            info.setText(f"configs/{s['config']}.yaml  ·  {s['id']}" if s else "")
            go.setEnabled(bool(s and not s['reason']))
        def launch():
            s=ls.currentItem().data(Qt.ItemDataRole.UserRole)
            try:self.w.jobs.start(s['id'])
            except (OSError,ValueError) as e:QMessageBox.warning(d,"任务启动失败",str(e));return
            d.accept();self.w.go(1);self.tabs.setCurrentWidget(self.task_table);self.w.refresh();self.w.notify("任务已提交到项目运行环境")
        end,el=box(gap=9);el.addStretch();el.addWidget(button("取消",d.reject));go=button("启动选中任务",launch,"Primary");el.addWidget(go);l.addWidget(end)
        ls.currentRowChanged.connect(lambda *_:changed());changed();d.exec()
    def cancel(self):
        i=self.task_table.currentRow()
        if self.tabs.currentWidget() is not self.task_table or i<0:self.w.notify("请在工作台任务中选中运行项");return
        j=self.jobs[i]
        if j['status']!='running':self.w.notify("该任务当前未运行");return
        if QMessageBox.question(self.w,"停止任务","停止由工作台启动的 "+j['label']+"？")!=QMessageBox.StandardButton.Yes:return
        try:self.w.jobs.cancel(j['id']);self.w.refresh()
        except ValueError as e:self.w.notify(str(e))
