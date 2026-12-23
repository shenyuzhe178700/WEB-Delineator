"""用于单区域下载的范围输入窗口；确认时复用下载多边形校验。"""
from __future__ import annotations

from .download_regions import region_from_bbox


class RegionInputDialog:
    def __init__(self, root, *, name='自定义海湾', dry_run=False,
                 start='', end='', output=''):
        import tkinter as tk
        from tkinter import ttk

        self.root = root
        self.result = None
        self.fields = {}
        self.error = tk.StringVar(master=root)
        root.title('海湾边界识别 — 下载范围输入')
        root.minsize(600, 500)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        body = ttk.Frame(root, padding=22)
        body.grid(row=0, column=0, sticky='nsew')
        body.columnconfigure(1, weight=1)
        ttk.Label(body, text='确定海湾数据下载范围',
                  font=('Microsoft YaHei UI', 15, 'bold')).grid(
                      row=0, column=0, columnspan=2, sticky='w', pady=(0, 12))
        ttk.Label(body, text='填写 WGS84 经纬度（十进制度），系统将范围转换为闭合矩形多边形。',
                  wraplength=530).grid(row=1, column=0, columnspan=2, sticky='w', pady=(0, 15))
        entries = []
        for row, (key, label, initial) in enumerate([
            ('name', '海湾名称', name),
            ('min_lon', '最小经度（西界）', ''),
            ('max_lon', '最大经度（东界）', ''),
            ('min_lat', '最小纬度（南界）', ''),
            ('max_lat', '最大纬度（北界）', ''),
        ], start=2):
            ttk.Label(body, text=label).grid(row=row, column=0, sticky='w', padx=(0, 18), pady=7)
            value = tk.StringVar(master=root, value=initial)
            self.fields[key] = value
            entry = ttk.Entry(body, textvariable=value, width=35)
            entry.grid(row=row, column=1, sticky='ew', pady=7)
            entries.append(entry)
        ttk.Label(body, text='范围请包含湾内、湾口、一定外海、岛屿和两侧陆地。西经、南纬使用负数。',
                  wraplength=530).grid(row=7, column=0, columnspan=2, sticky='w', pady=(12, 8))
        details = f'影像日期：{start} 至 {end}（结束日不包含）\n保存目录：{output}'
        ttk.Label(body, text=details, wraplength=530).grid(
            row=8, column=0, columnspan=2, sticky='w', pady=(0, 8))
        ttk.Label(body, textvariable=self.error, foreground='#b42318', wraplength=530).grid(
            row=9, column=0, columnspan=2, sticky='w', pady=(0, 8))
        buttons = ttk.Frame(body)
        buttons.grid(row=10, column=0, columnspan=2, sticky='e', pady=(8, 0))
        ttk.Button(buttons, text='取消', command=self.cancel).pack(side='left', padx=(0, 12))
        ttk.Button(buttons, text='确认并检查范围' if dry_run else '确认并继续下载',
                   command=self.submit).pack(side='left')
        root.protocol('WM_DELETE_WINDOW', self.cancel)
        root.bind('<Escape>', lambda event: self.cancel())
        root.bind('<Return>', lambda event: self.submit())
        entries[1].focus_set()

    def submit(self):
        try:
            values = [self.fields[key].get().strip() for key in
                      ('min_lon', 'min_lat', 'max_lon', 'max_lat')]
            if not self.fields['name'].get().strip() or not all(values):
                raise ValueError('请填写海湾名称及全部四项经纬度。')
            try:
                bounds = [float(value) for value in values]
            except ValueError as error:
                raise ValueError('经纬度请填写十进制数字，例如 118.25；不需要填写度符号。') from error
            region = region_from_bbox(self.fields['name'].get(), bounds)
        except ValueError as error:
            self.error.set(str(error))
            return
        self.result = region
        self.root.destroy()

    def cancel(self):
        self.result = None
        self.root.destroy()


def show_region_dialog(*, name='自定义海湾', dry_run=False,
                       start='', end='', output=''):
    """返回已验证区域；关闭窗口或取消时返回 None，不触发下载。"""
    try:
        import tkinter as tk
    except ImportError as error:
        raise RuntimeError('当前 Python 缺少 Tkinter，请安装 Tk 支持或使用 --bbox / --coordinates 输入。') from error
    try:
        root = tk.Tk()
    except tk.TclError as error:
        raise RuntimeError('无法打开范围窗口，请在桌面环境运行，或使用 --bbox / --coordinates 输入。') from error
    try:
        dialog = RegionInputDialog(root, name=name, dry_run=dry_run,
                                   start=start, end=end, output=output)
        root.update_idletasks()
        width = max(600, root.winfo_reqwidth())
        height = max(500, root.winfo_reqheight())
        x = max(0, (root.winfo_screenwidth() - width) // 2)
        y = max(0, (root.winfo_screenheight() - height) // 2)
        root.geometry(f'{width}x{height}+{x}+{y}')
        root.mainloop()
        return dialog.result
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass
