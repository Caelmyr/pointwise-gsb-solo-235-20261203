"""Source-preserving event windows, time tensors and explicitly rendered event movies."""
from io import BytesIO
from hashlib import sha256
import csv
import json

import numpy as np
from PIL import Image,ImageDraw

from .events import SCHEMA,decode,count_image,packet_from_frame,window
from .values import InputError,integer

MAX_TENSOR_CELLS=16000000
MAX_MOVIE_CELLS=8000000


def window_packet(frame,options):
    packet=packet_from_frame(frame)
    start,end,selected=window(packet,options)
    yy,xx=np.nonzero(packet.dead)
    gaps=[[max(a,start),min(b,end)] for a,b in packet.gaps if min(b,end)>max(a,start)]
    result={'schema':SCHEMA,'width':packet.width,'height':packet.height,
            'sensor':packet.sensor,'synthetic':packet.synthetic,'start_us':start,'end_us':end,
            'contrast_on':packet.contrast_on,'contrast_off':packet.contrast_off,
            'events':selected.tolist(),'missing_intervals_us':gaps,
            'dead_pixels':[[int(x),int(y)] for y,x in zip(yy,xx)],
            'derived_from_sha256':sha256(frame.original).hexdigest(),
            'derivation':'Time-window selection; original event timestamps and source pixels retained.'}
    raw=json.dumps(result,ensure_ascii=False,separators=(',',':')).encode()
    decoded=decode(raw)
    if not np.array_equal(decoded.data,selected):
        raise RuntimeError('The event-window export changed the actual event records.')
    return raw


def original_rows(frame,options):
    packet=packet_from_frame(frame)
    start,end,selected=window(packet,options)
    from io import StringIO
    output=StringIO(newline='')
    writer=csv.writer(output)
    writer.writerow(['t_us','x','y','polarity'])
    for row in selected:
        writer.writerow([int(value) for value in row])
    return output.getvalue().encode('utf-8')


def tensor_data(frame,options):
    packet=packet_from_frame(frame)
    start,end,selected=window(packet,options)
    bins=integer(options.get('tensor_bins',12),'Event tensor bins',2,200)
    if packet.width*packet.height*bins>MAX_TENSOR_CELLS:
        raise InputError('The requested event tensor exceeds 16 million sensor-bin cells.')
    edges=np.linspace(start,end,bins+1)
    positive=np.zeros((bins,*packet.shape),dtype=np.int32)
    negative=np.zeros_like(positive)
    if len(selected):
        index=np.minimum(bins-1,np.floor((selected[:,0]-start)*bins/(end-start)).astype(int))
        np.add.at(positive,(index,selected[:,2],selected[:,1]),selected[:,3]>0)
        np.add.at(negative,(index,selected[:,2],selected[:,1]),selected[:,3]<0)
    coverage=np.array([packet.coverage(a,b) for a,b in zip(edges,edges[1:])],dtype=float)
    complete=coverage>=np.diff(edges)-1e-7
    support=complete[:,None,None]&~packet.dead[None,:,:]
    return packet,edges,positive,negative,support


def tensor_file(frame,options):
    packet,edges,on,off,support=tensor_data(frame,options)
    output=BytesIO()
    np.savez_compressed(output,positive_count=on,negative_count=off,support=support,
                        time_edges_us=edges,contrast_on=np.asarray(packet.contrast_on),
                        contrast_off=np.asarray(packet.contrast_off),
                        original_sha256=np.array(sha256(frame.original).hexdigest()))
    return output.getvalue()


def tensor_preview(frame,options):
    packet,edges,on,off,support=tensor_data(frame,options)
    selected=integer(options.get('tensor_slice',0),'Displayed tensor slice',0,len(on)-1)
    report={'title':'Original event time tensor','time_edges_us':edges.tolist(),
            'statistics':{'time_bins':len(on),'sensor_width':packet.width,'sensor_height':packet.height,
                          'ON_events':int(on.sum()),'OFF_events':int(off.sum()),
                          'supported_sensor_bin_cells':int(support.sum()),'displayed_bin':selected},
            'axis_order':['time_bin','original_y','original_x'],
            'display_window_us':[float(edges[selected]),float(edges[selected+1])],
            'scope':'Counts are binned original threshold events; time bins intersecting a packet gap have unknown complete support.'}
    return report,{'main':(on[selected]-off[selected]).astype(float),'support':support[selected],
                   'positive_count':on[selected],'negative_count':off[selected]}


def movie_file(frame,options):
    packet=packet_from_frame(frame)
    start,end,selected=window(packet,options)
    frames=integer(options.get('movie_frames',12),'Rendered event movie frames',2,40)
    if packet.width*packet.height*frames>MAX_MOVIE_CELLS:
        raise InputError('Choose fewer movie frames to stay inside eight million rendered sensor cells.')
    edges=np.linspace(start,end,frames+1)
    images=[]
    global_peak=1.
    pairs=[]
    for a,b in zip(edges,edges[1:]):
        subset=selected[(selected[:,0]>=a)&(selected[:,0]<b)]
        on,off=count_image(packet,subset)
        pairs.append((on,off))
        global_peak=max(global_peak,float(on.max()),float(off.max()))
    for index,((a,b),(on,off)) in enumerate(zip(zip(edges,edges[1:]),pairs)):
        values=np.full((*packet.shape,3),245,dtype=np.uint8)
        values[:,:,0]=np.rint(245-190*off/global_peak).astype(np.uint8)
        values[:,:,2]=np.rint(245-190*on/global_peak).astype(np.uint8)
        values[:,:,1]=np.rint(245-170*np.maximum(on,off)/global_peak).astype(np.uint8)
        values[packet.dead]=[60,65,70]
        image=Image.fromarray(values)
        draw=ImageDraw.Draw(image)
        draw.rectangle((0,packet.height-14,packet.width-1,packet.height-1),fill=(30,35,40))
        kind='SYNTHETIC EVENTS' if packet.synthetic else 'RENDERED EVENTS'
        draw.text((2,packet.height-13),kind,fill='white')
        draw.text((2,2),f'{a:.0f}-{b:.0f} us',fill=(35,35,35))
        if packet.coverage(a,b)<b-a:
            draw=ImageDraw.Draw(image)
            draw.rectangle((0,0,packet.width-1,15),fill=(75,61,44))
            draw.text((2,2),'MISSING TIME',fill='white')
        images.append(image)
    output=BytesIO()
    images[0].save(output,format='GIF',save_all=True,append_images=images[1:],
                   loop=0,duration=integer(options.get('movie_display_ms',160),'Playback frame delay',20,2000),
                   optimize=False,disposal=2)
    return output.getvalue()


def clipped_events(frame,options):
    packet=packet_from_frame(frame)
    start,end,selected=window(packet,options)
    left=integer(options.get('left',0),'First source column',0,packet.width-1)
    right=integer(options.get('right',packet.width-1),'Last source column',left,packet.width-1)
    top=integer(options.get('top',0),'First source row',0,packet.height-1)
    bottom=integer(options.get('bottom',packet.height-1),'Last source row',top,packet.height-1)
    subset=selected[(selected[:,1]>=left)&(selected[:,1]<=right)&(selected[:,2]>=top)&(selected[:,2]<=bottom)]
    on,off=count_image(packet,subset)
    mask=np.zeros(packet.shape,dtype=bool)
    mask[top:bottom+1,left:right+1]=True
    support=mask&~packet.dead
    if packet.coverage(start,end)<end-start:
        support[:]=False
    return {'title':'Original spatial event window','original_bounds':[left,top,right,bottom],
            'window_us':[start,end],'statistics':{'original_events':len(selected),'inside_events':len(subset),
            'measured_source_pixels':int(support.sum())},
            'scope':'The source grid is retained. Events outside the declared spatial window are omitted, not moved.'},\
           {'main':on-off,'support':support,'selection':mask&~packet.dead,'positive_count':on,'negative_count':off}
