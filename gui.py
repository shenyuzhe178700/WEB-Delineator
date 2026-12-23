"""Local graphical workbench for the 1.1 workflow."""
from pathlib import Path
import csv
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from common import ROOT, read_json, write_json, resolve
from configuration import project_config

FIELDS = {
    '项目': [('bay_name','海湾名称','text')],
    '数据输入': [('sources.hydrobasins','HydroBASINS','file'),('sources.hydrorivers','HydroRIVERS','file'),('sources.dem','DEM','file'),('resources.coastline','参考海岸线','file'),('resources.standard_rivers','标准河网','file'),('resources.dams','闸坝数据','file'),('resources.fes_yaml','FES 配置','file')],
    '海湾提取': [('bay.input','本地合成影像','file'),('bay.bbox','研究范围 bbox（JSON 数组）','json'),('bay.start','开始日期','text'),('bay.end','结束日期','text'),('gee.project_id','GEE 项目 ID','text'),('bay.tide_source','潮位来源','text'),('bay.scale','影像尺度（米）','number'),('bay.temporal_config','时序配置','file'),('bay.boundary_config','边界配置','file')],
    '流域提取': [('water_polygon','单独运行时的海湾水体面','file'),('parameters.WORK_EPSG','工作坐标系 EPSG','number'),('parameters.STEP2_WATER_BUFFER_M','水体缓冲距离（米）','number'),('parameters.STEP3_COAST_SEARCH_M','海岸搜索距离（米）','number'),('parameters.STEP4_RIVER_EXTEND_M','河流延伸距离（米）','number'),('parameters.STEP5_RIVER_COVER_RATIO','河网覆盖比例','number'),('parameters.STEP7_BURN_DEPTH_M','河网下切深度（米）','number'),('parameters.STEP8_COARSEN_FACTOR','合并尺度','number'),('parameters.STEP8_SMALL_AREA_KM2','小面面积（km²）','number'),('parameters.STEP8_MIN_SHARED_BOUNDARY_M','最小共享边界（米）','number'),('parameters.STEP9_COAST_RESTORE_M','海岸恢复距离（米）','number'),('parameters.STEP10_COAST_BUFFER_M','海岸缓冲距离（米）','number'),('parameters.STEP10_BAY_SELECT_BUFFER_M','入湾筛选缓冲（米）','number')],
    '目标河流': [('river_selection.min_order','最低河流等级','number'),('river_selection.mouth_proximity_m','口门距离容差（米）','number')],
    '河口提取': [('estuary.mode','模式 online / upper_run / case_root','text'),('estuary.upper_config','上界配置','file'),('estuary.config','河口配置','file'),('estuary.upper_run','已有上界运行目录','dir'),('estuary.case_root','本地案例目录','dir'),('estuary.dam_shp','闸坝覆盖数据','file'),('estuary.dams_enabled','启用闸坝 true / false','bool')],
    '空间连接': [('spatial.enabled','启用空间连接 true / false','bool'),('spatial.tolerance_m','关系距离容差（米）','number'),('spatial.max_gap_km2','补隙面积上限（km²）','number')],
}

def layer_style(path, geometry=''):
    """Choose recognizable styles from the dataset name, with stable fallback colors."""
    name=Path(path).stem.lower()
    rules=[(('upper_boundary','lower_boundary','transect','湾口线','上下界','边界线'), '#d0444b','边界'),
           (('mainstem','axis','干流','主链','轴线'), '#e05a25','干流'),
           (('river_water','estuary_extent','estuary','河口'), '#a65fc1','河口'),
           (('network','rivers','河网','水系'), '#218ca5','河网'),
           (('catchment','basin','流域'), '#d5ad54','流域'),
           (('bay','海湾','水体面','水域'), '#3588c5','海湾水体')]
    for words,color,label in rules:
        if any(word in name for word in words):return color,label
    palette=('#4f9b77','#d17a3f','#8572b2','#bc6984','#579eae','#9c873d','#657ea8','#7b9b51')
    return palette[int(hashlib.sha256(str(path).encode('utf-8')).hexdigest()[:8],16)%len(palette)],'其他图层'

def get_value(obj, key):
    for part in key.split('.'):
        obj = obj.get(part, {}) if isinstance(obj, dict) else None
    return obj if obj != {} else None

def set_value(obj, key, value):
    parts = key.split('.')
    for part in parts[:-1]: obj = obj.setdefault(part, {})
    obj[parts[-1]] = value

def parse_value(value, kind):
    value = value.strip()
    if not value: return None
    if kind == 'bool':
        if value.lower() not in ('true','false'): raise ValueError('布尔值请输入 true 或 false')
        return value.lower() == 'true'
    if kind == 'number':
        v = float(value)
        if not __import__('math').isfinite(v): raise ValueError('数值必须有限')
        return int(v) if v.is_integer() else v
    if kind == 'json':
        return json.loads(value)
    return value

def default_environments(project):
    """Preserve explicit environments and discover common local defaults."""
    env=project.setdefault('environments',{})
    for role in ('bay_python','estuary_python','upper_python','catalogue_python','spatial_python'):
        if not env.get(role): env[role]=sys.executable
    if not env.get('arcgis_python'):
        candidates=[]
        for base in (os.environ.get('PROGRAMFILES'),os.environ.get('LOCALAPPDATA')):
            if base:
                root=Path(base)/'ArcGIS'/'Pro'/'bin'/'Python'/'envs'
                candidates.extend([root/'arcgispro-py3'/'python.exe', *sorted(root.glob('*/python.exe'))])
        env['arcgis_python']=next((str(p) for p in candidates if p.is_file()),None)
    return project

class Workbench:
    def __init__(self, root):
        self.root=root; root.title('流域—河口—海湾工具箱 1.1'); root.geometry('1400x850')
        self.project=None; self.catchment=None; self.path=None; self.vars={}; self.process=None; self.events=queue.Queue()
        self.output=tk.StringVar(); self.state=tk.StringVar(value='请新建或打开项目')
        toolbar=ttk.Frame(root, padding=6); toolbar.pack(fill='x')
        for label,action in [('新建项目',self.new),('打开项目',self.open),('保存项目',self.save),('环境检查',self.check),('生成计划',self.plan),('运行完整流程',self.run),('继续运行',self.resume)]: ttk.Button(toolbar,text=label,command=action).pack(side='left',padx=3)
        for label,module in [('单独运行海湾','bay'),('单独运行流域','catchment'),('单独运行河口','estuary')]: ttk.Button(toolbar,text=label,command=lambda m=module:self.run_module(m)).pack(side='left',padx=2)
        ttk.Label(toolbar,text='运行目录').pack(side='left',padx=(15,3)); ttk.Entry(toolbar,textvariable=self.output,width=35).pack(side='left',fill='x',expand=True); ttk.Button(toolbar,text='选择',command=self.choose_output).pack(side='left')
        split=ttk.Panedwindow(root,orient='horizontal'); split.pack(fill='both',expand=True)
        self.tabs=ttk.Notebook(split); split.add(self.tabs,weight=2)
        for title, fields in FIELDS.items(): self.make_form(title,fields)
        self.river_frame=ttk.Frame(self.tabs,padding=8); self.tabs.add(self.river_frame,text='河流选择')
        ttk.Label(self.river_frame,text='选择需要处理的河流，双击查看该河流预览').pack(anchor='w')
        self.tree=ttk.Treeview(self.river_frame,columns=('name','order','length','ready'),show='headings',selectmode='extended',height=12)
        for col,label in [('name','名称 / ID'),('order','等级'),('length','长度 km'),('ready','状态')]: self.tree.heading(col,text=label); self.tree.column(col,width=100)
        self.tree.pack(fill='both',expand=True); self.tree.bind('<<TreeviewSelect>>',self.preview_river)
        ttk.Button(self.river_frame,text='使用所选河流继续',command=self.resume_selection).pack(pady=8)
        view=ttk.Frame(split,padding=5); split.add(view,weight=3)
        bar=ttk.Frame(view); bar.pack(fill='x'); ttk.Label(bar,text='成果预览').pack(side='left')
        ttk.Button(bar,text='添加图层',command=self.add_layer).pack(side='left',padx=5); ttk.Button(bar,text='清空图层',command=self.clear_layers).pack(side='left'); ttk.Button(bar,text='刷新成果',command=self.refresh).pack(side='left',padx=5); ttk.Button(bar,text='打开输出目录',command=self.open_output).pack(side='left')
        ttk.Label(view,text='已发现的成果（双击添加到地图）').pack(anchor='w')
        self.results=tk.Listbox(view,height=5); self.results.pack(fill='x'); self.results.bind('<Double-1>',self.preview_result)
        self.layers=tk.Listbox(view,height=5,selectmode='extended'); self.layers.pack(fill='x'); self.layers.bind('<<ListboxSelect>>',lambda e:self.draw())
        self.figure=None
        try:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
            self.figure=Figure(figsize=(7,5)); self.ax=self.figure.add_subplot(111); self.canvas=FigureCanvasTkAgg(self.figure,master=view); self.canvas.get_tk_widget().pack(fill='both',expand=True); NavigationToolbar2Tk(self.canvas,view).update()
        except Exception as exc:
            ttk.Label(view,text='地图组件不可用：'+str(exc)).pack(fill='both',expand=True)
        self.log=tk.Text(root,height=8,wrap='word'); self.log.pack(fill='x'); ttk.Label(root,textvariable=self.state,anchor='w').pack(fill='x')
        modules=ttk.Frame(self.river_frame); modules.pack(fill='x')
        ttk.Button(modules,text='打开原候选预览页面',command=self.open_catalogue).pack(side='left')
        root.after(300,self.poll); self.new()

    def make_form(self,title,fields):
        outer=ttk.Frame(self.tabs); self.tabs.add(outer,text=title)
        canvas=tk.Canvas(outer,highlightthickness=0); scroll=ttk.Scrollbar(outer,orient='vertical',command=canvas.yview); canvas.configure(yscrollcommand=scroll.set); scroll.pack(side='right',fill='y'); canvas.pack(side='left',fill='both',expand=True)
        frame=ttk.Frame(canvas,padding=10); window=canvas.create_window((0,0),window=frame,anchor='nw'); frame.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all'))); canvas.bind('<Configure>',lambda e:canvas.itemconfigure(window,width=e.width)); frame.columnconfigure(1,weight=1)
        for i,(key,label,kind) in enumerate(fields):
            ttk.Label(frame,text=label).grid(row=i,column=0,sticky='w',padx=4,pady=5); v=tk.StringVar(); self.vars[key]=(v,kind); ttk.Entry(frame,textvariable=v).grid(row=i,column=1,sticky='ew',padx=4)
            if kind in ('file','dir'): ttk.Button(frame,text='浏览',command=lambda v=v,k=kind:self.browse(v,k)).grid(row=i,column=2)
    def browse(self,var,kind):
        p=filedialog.askdirectory() if kind=='dir' else filedialog.askopenfilename()
        if p: var.set(p)
    def choose_output(self):
        p=filedialog.askdirectory(title='选择运行目录的上级目录')
        if p:
            name=__import__('datetime').datetime.now().strftime('run_%Y%m%d_%H%M%S'); self.output.set(str(Path(p)/name))
    def load_project(self,path):
        self.path=Path(path).resolve(); self.project=default_environments(project_config(self.path)); cp=Path(self.project['catchment_config']); self.catchment=read_json(cp)
        for k,v in self.catchment.get('sources',{}).items():
            if v: self.catchment['sources'][k]=str(resolve(v,cp))
        if self.catchment.get('water_polygon'): self.catchment['water_polygon']=str(resolve(self.catchment['water_polygon'],cp))
        for key,(var,kind) in self.vars.items():
            obj=self.catchment if key == 'water_polygon' or key.startswith(('sources.','parameters.')) else self.project
            value=get_value(obj,key); var.set('' if value is None else json.dumps(value,ensure_ascii=False) if isinstance(value,(list,dict,bool)) else str(value))
        self.state.set('项目：'+str(self.path))
    def new(self): self.load_project(ROOT/'configs/project.example.json'); self.path=None; self.state.set('新项目：请填写参数并保存')
    def open(self):
        p=filedialog.askopenfilename(filetypes=[('项目配置','*.json')]);
        if p:
            try: self.load_project(p)
            except Exception as e: messagebox.showerror('打开失败',str(e))
    def save(self):
        try:
            if not self.path:
                p=filedialog.asksaveasfilename(defaultextension='.json',filetypes=[('项目配置','*.json')],title='保存项目配置')
                if not p:return False
                self.path=Path(p).resolve()
            for key,(var,kind) in self.vars.items():
                obj=self.catchment if key == 'water_polygon' or key.startswith(('sources.','parameters.')) else self.project
                set_value(obj,key,parse_value(var.get(),kind))
            self.project.setdefault('workflow',{})['review_policy']='continue'
            self.catchment['bay_name']=self.project['bay_name']
            cp=self.path.with_name(self.path.stem+'.catchment.json')
            self.project['catchment_config']=str(cp)
            write_json(cp,self.catchment); write_json(self.path,self.project); self.state.set('已保存：'+str(self.path)); return True
        except Exception as e: messagebox.showerror('保存失败',str(e)); return False
    def command(self,args):
        if self.process: messagebox.showinfo('正在运行','请等待当前任务结束'); return
        self.log.insert('end','\n> '+ ' '.join(map(str,args))+'\n'); self.log.see('end'); self.state.set('正在运行…')
        def worker():
            try:
                env=dict(os.environ,PYTHONIOENCODING='utf-8')
                self.process=subprocess.Popen([sys.executable,'-u',str(ROOT/'toolbox.py'),*map(str,args)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=env)
                for line in self.process.stdout:self.events.put(('log',line))
                self.events.put(('done',self.process.wait()))
            except Exception as e:self.events.put(('error',str(e)))
        self.process=True; threading.Thread(target=worker,daemon=True).start()
    def poll(self):
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind=='log':self.log.insert('end',value); self.log.see('end')
                else:
                    self.process=None; self.state.set('运行结束，退出码 '+str(value) if kind=='done' else '运行失败：'+value); self.refresh()
        except queue.Empty:pass
        self.root.after(300,self.poll)
    def check(self):
        if self.save(): self.command(['check','--project',self.path,'--runtime','--modules','bay','catchment','estuary','catalogue'])
    def target(self):
        if not self.output.get(): messagebox.showerror('缺少运行目录','请选择运行目录'); return None
        return Path(self.output.get()).resolve()
    def plan(self):
        if not self.save():return
        p=self.target()
        if p:self.command(['workflow','--project',self.path,'--output',str(p)+'_plan'])
    def run(self):
        if not self.save():return
        p=self.target()
        if p:self.command(['workflow','--project',self.path,'--output',p,'--execute'])
    def resume(self):
        if not self.save():return
        p=self.target()
        if p:self.command(['workflow','--project',self.path,'--output',p,'--execute','--resume'])
    def run_module(self,module):
        if not self.save():return
        p=self.target()
        if not p:return
        args=[module,'--project',self.path,'--output',str(p)+'_'+module,'--execute']
        if module=='estuary':
            selection=filedialog.askopenfilename(title='选择河流清单 selected_rivers.json（本地模式可取消）',filetypes=[('JSON','*.json')])
            if selection:args.extend(['--selection',selection])
        self.command(args)
    def refresh(self):
        if not self.output.get():return
        p=Path(self.output.get()); status=p/'status.json'
        self.results.delete(0,'end')
        if p.is_dir():
            for f in sorted(p.rglob('*')):
                if f.is_file() and f.suffix.lower() in ('.shp','.gpkg','.geojson','.tif','.tiff') and 'continuity_inputs' not in f.parts:
                    self.results.insert('end',str(f))
        if status.exists():
            try:
                s=read_json(status); self.state.set('流程状态：'+str(s.get('status'))+'  '+str(s.get('error',s.get('reason',''))))
                cat=s.get('stages',{}).get('catalogue',{}).get('catalogue_dir')
                if cat and (Path(cat)/'catalogue.json').exists():
                    self.catalogue=read_json(Path(cat)/'catalogue.json'); self.tree.delete(*self.tree.get_children())
                    for r in self.catalogue['candidates']:
                        self.tree.insert('', 'end',iid=str(r['river_id']),values=(r.get('display_name') or r['river_id'],r.get('river_order',''),r.get('length_km',''),'可选择' if r.get('ready') else '不可用'))
                    if s.get('status')=='awaiting_selection':self.tabs.select(self.river_frame)
            except Exception as e:self.log.insert('end','读取状态失败：'+str(e)+'\n')
    def preview_result(self,event=None):
        selection=self.results.curselection()
        if selection:self.add_path(self.results.get(selection[0]))
    def open_catalogue(self):
        p=self.target()
        if not p:return
        try:
            state=read_json(p/'status.json'); folder=Path(state['stages']['catalogue']['catalogue_dir']); os.startfile(str(folder/'选择河流.html'))
        except Exception as e:messagebox.showerror('无法打开',str(e))
    def resume_selection(self):
        ids=self.tree.selection()
        if not ids:messagebox.showerror('未选择河流','请在列表中选择至少一条河流');return
        candidates={str(r['river_id']):r for r in self.catalogue['candidates']}
        if any(not candidates[i].get('ready') for i in ids):messagebox.showerror('无法选择','所选河流中有不可用对象');return
        p=self.target()
        if not p or not self.save():return
        selection=p/'gui_selection.csv'
        with selection.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['selected','mouth_confirmed','river_id']);writer.writeheader();writer.writerows({'selected':1,'mouth_confirmed':1,'river_id':rid} for rid in ids)
        self.command(['workflow','--project',self.path,'--output',p,'--execute','--resume','--selection-csv',selection])
    def preview_river(self,event=None):
        ids=self.tree.selection()
        if len(ids)!=1:return
        r=next((x for x in self.catalogue['candidates'] if str(x['river_id'])==ids[0]),None)
        if r and r.get('mainstem_shp'):self.add_path(r['mainstem_shp'])
    def add_layer(self):
        p=filedialog.askopenfilename(filetypes=[('空间数据','*.shp *.gpkg *.geojson *.tif *.tiff'),('所有文件','*.*')])
        if p:self.add_path(p)
    def add_path(self,p):
        if p not in self.layers.get(0,'end'):
            self.layers.insert('end',p)
            color,_=layer_style(p)
            self.layers.itemconfig('end',foreground=color)
        self.layers.selection_set(0,'end');self.draw()
    def clear_layers(self): self.layers.delete(0,'end');self.draw()
    def draw(self):
        if not self.figure:return
        self.ax.clear()
        try:
            import geopandas as gpd
            from matplotlib.lines import Line2D
            from matplotlib.patches import Patch
            from matplotlib import font_manager
            available={f.name for f in font_manager.fontManager.ttflist}
            self.ax.tick_params(labelsize=8)
            legend=[]
            target_crs=None; used_colors=set()
            for index in self.layers.curselection():
                p=self.layers.get(index)
                if p.lower().endswith(('.tif','.tiff')):
                    import rasterio
                    from rasterio.plot import show
                    with rasterio.open(p) as src:
                        if not src.crs: raise ValueError('图层缺少坐标系：'+p)
                        if target_crs and src.crs != target_crs: raise ValueError('栅格坐标系与其他图层不同，请先重投影：'+p)
                        target_crs=src.crs; show(src,ax=self.ax,cmap='gray',zorder=0)
                        legend.append(Patch(facecolor='#909090',label=Path(p).name+' [栅格]'))
                else:
                    frame=gpd.read_file(p)
                    if frame.crs is None: raise ValueError('图层缺少坐标系：'+p)
                    if target_crs: frame=frame.to_crs(target_crs)
                    else: target_crs=frame.crs
                    color,label=layer_style(p)
                    if color in used_colors:
                        for alternate in ('#e46f39','#65a96c','#b568a7','#299eac','#b08d36','#607bc4','#c75868','#8b9c4d'):
                            if alternate not in used_colors:
                                color=alternate; break
                    used_colors.add(color)
                    self.layers.itemconfig(index,foreground=color)
                    types=set(frame.geom_type)
                    legend_label=Path(p).name+' ['+label+']'
                    if types <= {'Polygon','MultiPolygon'}:
                        frame.plot(ax=self.ax,facecolor=color,edgecolor=color,alpha=.35,linewidth=.8,zorder=2)
                        legend.append(Patch(facecolor=color,edgecolor=color,alpha=.5,label=legend_label))
                    elif types <= {'LineString','MultiLineString'}:
                        frame.plot(ax=self.ax,color=color,linewidth=1.6,zorder=4)
                        legend.append(Line2D([0],[0],color=color,lw=2,label=legend_label))
                    else:
                        frame.plot(ax=self.ax,color=color,markersize=18,zorder=5)
                        legend.append(Line2D([0],[0],color=color,marker='o',linestyle='',label=legend_label))
            if legend:
                font=next((n for n in ('Microsoft YaHei','SimHei','Noto Sans CJK SC') if n in available),None)
                self.ax.legend(handles=legend,loc='upper right',prop={'family':font,'size':8} if font else {'size':8},framealpha=.9)
            self.canvas.draw_idle()
        except Exception as e:self.log.insert('end','预览失败：'+str(e)+'\n')
    def open_output(self):
        p=self.target()
        if p and p.exists():os.startfile(str(p))

def main(argv=None):
    root=tk.Tk(); Workbench(root); root.mainloop(); return 0

if __name__=='__main__':raise SystemExit(main())
