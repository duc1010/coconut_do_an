"""Generate Vietnamese figures and CSV from the original Coconut train-only audit.
Usage: python ve_bieu_do_input_size.py --audit baseline_input_audit.json --out outputs/input_size_evidence
Accepts plain JSON or PowerShell transcript (UTF-8/UTF-16). Does not touch dataset.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def read_audit(path):
    raw = Path(path).read_bytes()
    encoding = 'utf-16' if raw.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig'
    text = raw.decode(encoding)
    # Supports pasted terminal logs with commands before and prompt after JSON.
    start = text.index('{')
    data, _ = json.JSONDecoder().raw_decode(text[start:])
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit', type=Path, default=Path('baseline_input_audit.json'))
    p.add_argument('--out', type=Path, default=Path('outputs/input_size_evidence'))
    args = p.parse_args()
    a = read_audit(args.audit)
    d = a['detection']; c = a['classification']['classes']
    sizes = sorted(map(int, d['candidates']))
    if 768 not in sizes: raise ValueError('Audit must include 768')
    rows = []
    for s in sizes:
        x = d['candidates'][str(s)]; q = x['bbox_short_side_px']; b = x['short_side_below_px_pct']
        ncls = sum(k['images'] for k in c.values())
        rows.append(dict(size=s, pixels=s*s, pixel_ratio_768=s*s/768**2,
                         bbox_lt8_pct=b['8'], bbox_lt16_pct=b['16'], bbox_lt24_pct=b['24'], bbox_lt32_pct=b['32'],
                         bbox_min_px=q['min'], bbox_p05_px=q['p05'], bbox_p10_px=q['p10'], bbox_p25_px=q['p25'],
                         bbox_median_px=q['median'], bbox_p75_px=q['p75'], bbox_p90_px=q['p90'],
                         mean_padding_pct=x['mean_padding_pct'],
                         cls_upscaled_pct=sum(k['images']*k['candidates'][str(s)]['upscaled_images_pct'] for k in c.values())/ncls))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'thong_ke_input_size.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#23354a','xtick.color':'#23354a','ytick.color':'#23354a','figure.facecolor':'white'})
    blue, green, orange, muted = '#386ca5', '#087f68', '#cb7731', '#9aacc0'
    x = list(range(len(sizes)))
    def vals(k): return [r[k] for r in rows]
    def new(title, subtitle, figsize=(10.5,6.1)):
        fig, ax = plt.subplots(figsize=figsize)
        fig.text(.11,.94,title,fontsize=18,fontweight='bold',color='#172c43')
        fig.text(.11,.895,subtitle,fontsize=10,color='#53677a')
        fig.subplots_adjust(left=.12,right=.96,bottom=.18,top=.82)
        ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
        return fig,ax
    def finish(fig, name, note):
        fig.text(.12,.045,note,fontsize=9,color='#53677a',wrap=True)
        fig.savefig(args.out/(name+'.png'),dpi=220,bbox_inches='tight',pad_inches=.2)
        plt.close(fig)
    def size_axis(ax):
        ax.set_xticks(x, [str(s) for s in sizes]); ax.set_xlabel('Kích thước đầu vào S × S (pixel)')
        ax.axvline(sizes.index(768),color=green,ls='--',lw=1.2,alpha=.7)
    # Figure 1: most common original dimensions, other sizes pooled.
    top=d['top_sizes'][:9]; counts=[k['count'] for k in top]; labels=[f"{k['width']} × {k['height']}" for k in top]
    labels.append(f"{d['distinct_sizes']-len(top)} kích thước khác"); counts.append(d['train_images']-sum(counts))
    fig,ax=new('Độ phân giải ảnh Detection gốc',f"Tập train: {d['train_images']:,} ảnh • {d['distinct_sizes']} kích thước khác nhau".replace(',','.'))
    bars=ax.barh(labels[::-1],counts[::-1],color=blue); ax.bar_label(bars,padding=4); ax.set_xlabel('Số ảnh'); ax.set_xlim(0,max(counts)*1.18); ax.grid(axis='x',alpha=.2); ax.grid(axis='y',visible=False)
    fig.subplots_adjust(left=.25,bottom=.18); finish(fig,'01_phan_bo_kich_thuoc_anh','Nguồn: audit tập train. Nhóm khác được gộp từ những kích thước không nằm trong top 9.')
    # Figure 2: actual simulated small-box fractions, not accuracy.
    fig,ax=new('Tỷ lệ bounding box nhỏ sau letterbox',f"Mô phỏng hình học trên {d['train_boxes']:,} bounding box của tập train".replace(',','.'))
    for k,label,color in [('bbox_lt8_pct','Dưới 8 px',muted),('bbox_lt16_pct','Dưới 16 px',blue),('bbox_lt24_pct','Dưới 24 px',green),('bbox_lt32_pct','Dưới 32 px',orange)]:
        ax.plot(x,vals(k),marker='o',lw=2,label=label,color=color)
    size_axis(ax); ax.set_ylabel('Tỷ lệ box (%)'); ax.yaxis.set_major_formatter(PercentFormatter(100)); ax.set_ylim(0,max(vals('bbox_lt32_pct'))*1.22); ax.legend(ncol=2,loc='upper right',frameon=False)
    i=sizes.index(768)
    for k,dy,color in [('bbox_lt16_pct',8,blue),('bbox_lt24_pct',7,green),('bbox_lt32_pct',8,orange)]:
        v=vals(k)[i]; ax.annotate(f'{v:.2f}%',(i,v),xytext=(7,dy),textcoords='offset points',fontsize=10,color=color,fontweight='bold')
    finish(fig,'02_ty_le_bbox_nho','Cạnh ngắn của box; các ngưỡng chỉ dùng phân tích hình học, không phải giới hạn nhận diện của model.')
    # Figure 3: distribution quantiles, no reconstructed raw distribution.
    fig,ax=new('Phân vị cạnh ngắn bounding box', 'Dải P10–P90, P25–P75 và trung vị; đơn vị pixel sau letterbox')
    ax.fill_between(x,vals('bbox_p10_px'),vals('bbox_p90_px'),color=blue,alpha=.12,label='P10–P90')
    ax.fill_between(x,vals('bbox_p25_px'),vals('bbox_p75_px'),color=blue,alpha=.25,label='P25–P75')
    ax.plot(x,vals('bbox_median_px'),color=blue,marker='o',lw=2,label='Trung vị'); ax.plot(x,vals('bbox_p05_px'),color=orange,marker='s',lw=1.5,label='P05')
    ax.axhline(24,color='#65788b',ls=':',lw=1.3,label='Mốc 24 px'); size_axis(ax); ax.set_ylabel('Cạnh ngắn (px)'); ax.legend(loc='upper left',frameon=False,ncol=2)
    for k,dy in [('bbox_median_px',8),('bbox_p05_px',-15)]: ax.annotate(f'{vals(k)[i]:.2f}',(i,vals(k)[i]),xytext=(8,dy),textcoords='offset points',fontweight='bold',color=green)
    finish(fig,'03_phan_vi_bbox','P05 là phân vị 5%, không phải giá trị nhỏ nhất. Không suy diễn histogram từ các phân vị.')
    # Figure 4: two-dimensional trade-off, axes in actual units.
    fig,ax=new('Đánh đổi giữa chi phí pixel và box nhỏ','Mỗi điểm là một ứng viên kích thước; hướng mong muốn: xuống dưới và sang trái')
    cost=vals('pixel_ratio_768'); small=vals('bbox_lt24_pct')
    ax.plot(cost,small,color=muted,lw=1.5,zorder=1)
    ax.scatter(cost,small,c=[green if s==768 else blue for s in sizes],s=[145 if s==768 else 65 for s in sizes],zorder=3)
    for s,xx,yy in zip(sizes,cost,small): ax.annotate(f'{s}\n{yy:.2f}%',(xx,yy),xytext=(8,25 if s==768 else (7 if s!=1088 else 12)),textcoords='offset points',color=green if s==768 else '#23354a',fontweight='bold' if s==768 else 'normal')
    ax.axhline(6,ls='--',lw=1,color=green,label='Mốc đề xuất 6% (sau audit)'); ax.set_xlim(0,2.26); ax.set_ylim(0,max(small)*1.18); ax.set_xlabel('Diện tích tensor so với 768 (lần)'); ax.set_ylabel('Box có cạnh ngắn dưới 24 px (%)'); ax.yaxis.set_major_formatter(PercentFormatter(100)); ax.legend(loc='upper right',frameon=False)
    finish(fig,'04_danh_doi_pixel_bbox','Diện tích tensor chỉ là đại lượng đại diện chi phí, không phải FLOPs, VRAM hoặc latency đo được.')
    # Figure 5: classification original crop size, input pixel budgets.
    fig,ax=new('Ngân sách pixel đối với ảnh Classification','9.032 ảnh train đều có kích thước lưu trữ 1080 × 1080' if sum(k['images'] for k in c.values())==9032 and all(k['distinct_sizes']==1 and k['top_sizes'][0]['width']==1080 and k['top_sizes'][0]['height']==1080 for k in c.values()) else 'So sánh các kích thước ứng viên với mốc tham chiếu 1080 × 1080')
    percent=[100*s*s/1080**2 for s in sizes]; bars=ax.bar(x,percent,color=[green if s==768 else muted for s in sizes],width=.63); ax.bar_label(bars,labels=[f'{v:.1f}%' for v in percent],padding=4); ax.axhline(100,ls='--',color=blue,label='Mốc 1080 × 1080'); size_axis(ax); ax.set_ylim(0,max(125,max(percent)*1.15)); ax.set_ylabel('Số pixel so với ảnh 1080² (%)'); ax.yaxis.set_major_formatter(PercentFormatter(100)); ax.legend(frameon=False,loc='upper left')
    finish(fig,'05_ngan_sach_pixel_classification','Tỷ lệ số pixel không phải tỷ lệ thông tin thị giác giữ lại. Upscale không tạo thêm chi tiết gốc.')
    print(f'Generated 5 PNG figures and CSV in {args.out.resolve()}')

if __name__=='__main__': main()
