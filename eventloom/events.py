"""Validated asynchronous image-sensor events and their original time coverage."""
from dataclasses import dataclass
from io import BytesIO
import json
import math

import numpy as np
from PIL import Image

from .values import InputError, integer, mapping, sequence, value_range

SCHEMA = 'eventloom-events-v1'
MAX_EVENTS = 300000
MAX_BYTES = 18*1024**2


@dataclass(frozen=True)
class EventPacket:
    width: int
    height: int
    start_us: int
    end_us: int
    data: np.ndarray
    dead: np.ndarray
    gaps: tuple
    contrast_on: float
    contrast_off: float
    sensor: str
    synthetic: bool

    @property
    def shape(self):
        return self.height, self.width

    @property
    def duration_us(self):
        return self.end_us-self.start_us

    @property
    def observed_us(self):
        return self.duration_us-sum(end-start for start,end in self.gaps)

    def select(self, start, stop):
        return self.data[(self.data[:, 0] >= start) & (self.data[:, 0] < stop)]

    def coverage(self, start, stop):
        missing = sum(max(0, min(stop,b)-max(start,a)) for a,b in self.gaps)
        return max(0, stop-start-missing)

    def report(self):
        return {'schema':SCHEMA,'sensor':self.sensor,'width':self.width,'height':self.height,
                'start_us':self.start_us,'end_us':self.end_us,'duration_us':self.duration_us,
                'reported_events':len(self.data),'observed_duration_us':self.observed_us,
                'missing_time_intervals_us':[list(x) for x in self.gaps],
                'dead_pixels':int(self.dead.sum()),'contrast_on_log_units':self.contrast_on,
                'contrast_off_log_units':self.contrast_off,'synthetic':self.synthetic,
                'convention':'t_us,x,y,polarity; ON=+1, OFF=-1; half-open time windows'}


def whole(value, label, low, high):
    return integer(value,label,low,high)


def decode(raw):
    if not isinstance(raw,bytes) or not raw or len(raw)>MAX_BYTES:
        raise InputError('Choose a nonempty event packet within 18 MiB.')
    try:
        obj=json.loads(raw)
    except (ValueError,UnicodeError) as error:
        raise InputError('The event packet must be one UTF-8 JSON object.') from error
    obj=mapping(obj,'Event packet')
    if obj.get('schema')!=SCHEMA:
        raise InputError('The event packet schema must be eventloom-events-v1.')
    width=whole(obj.get('width'),'Sensor width',8,1024)
    height=whole(obj.get('height'),'Sensor height',8,1024)
    if width*height>750000:
        raise InputError('The sensor exceeds the supported 750,000 pixel image budget.')
    start=whole(obj.get('start_us'),'First recorded microsecond',0,2**52)
    end=whole(obj.get('end_us'),'End microsecond',start+1,start+10**12)
    values=sequence(obj.get('events'),'Asynchronous original events',0,MAX_EVENTS)
    records=[]
    previous=start
    for index,row in enumerate(values):
        row=sequence(row,'Event [t_us,x,y,polarity]',4,4)
        t=whole(row[0],'Event microsecond',start,end-1)
        x=whole(row[1],'Event column',0,width-1)
        y=whole(row[2],'Event row',0,height-1)
        p=whole(row[3],'Event polarity',-1,1)
        if p==0:
            raise InputError('Each event polarity must be ON (+1) or OFF (-1).')
        if t<previous:
            raise InputError('Original events must be recorded in nondecreasing timestamp order.')
        previous=t
        records.append([t,x,y,p])
    data=np.asarray(records,dtype=np.int64).reshape((-1,4))
    dead=np.zeros((height,width),dtype=bool)
    for point in sequence(obj.get('dead_pixels',[]),'Explicit dead pixels',0,min(width*height,50000)):
        x,y=sequence(point,'Dead-pixel source coordinate',2,2)
        x=whole(x,'Dead column',0,width-1)
        y=whole(y,'Dead row',0,height-1)
        dead[y,x]=True
    if len(data) and np.any(dead[data[:,2],data[:,1]]):
        raise InputError('An original event claims a pixel that this same packet marks dead.')
    gaps=[]
    last=start
    for interval in sequence(obj.get('missing_intervals_us',[]),'Missing packet intervals',0,10000):
        a,b=sequence(interval,'Missing half-open interval',2,2)
        a=whole(a,'Missing interval start',start,end-1)
        b=whole(b,'Missing interval end',a+1,end)
        if a<last:
            raise InputError('Missing intervals must be ordered and disjoint.')
        if len(data) and np.any((data[:,0]>=a)&(data[:,0]<b)):
            raise InputError('A packet cannot both measure and mark missing the same event time.')
        gaps.append((a,b));last=b
    on=value_range(obj.get('contrast_on',.2),'ON natural-log threshold',.00001,5)
    off=value_range(obj.get('contrast_off',on),'OFF natural-log threshold',.00001,5)
    sensor=obj.get('sensor','Unlabelled event sensor')
    if not isinstance(sensor,str) or not sensor.strip() or len(sensor)>120:
        raise InputError('Use a short sensor name in the event packet.')
    synthetic=obj.get('synthetic',False)
    if not isinstance(synthetic,bool):
        raise InputError('The synthetic marker must be a boolean.')
    return EventPacket(width,height,start,end,data,dead,tuple(gaps),on,off,sensor,synthetic)


def is_packet(raw):
    if not isinstance(raw,bytes):
        return False
    return raw.lstrip().startswith(b'{') and b'"eventloom-events-v1"' in raw[:500]


def count_image(packet, records=None):
    records=packet.data if records is None else records
    positive=np.zeros(packet.shape,dtype=float)
    negative=np.zeros(packet.shape,dtype=float)
    if len(records):
        np.add.at(positive,(records[:,2],records[:,1]),records[:,3]>0)
        np.add.at(negative,(records[:,2],records[:,1]),records[:,3]<0)
    return positive,negative


def preview(packet):
    on,off=count_image(packet)
    peak=max(1,float(max(on.max(),off.max())))
    rgb=np.full((*packet.shape,3),245,dtype=np.uint8)
    rgb[:,:,0]=np.rint(245-180*off/peak).astype(np.uint8)
    rgb[:,:,2]=np.rint(245-180*on/peak).astype(np.uint8)
    rgb[:,:,1]=np.rint(245-160*np.maximum(on,off)/peak).astype(np.uint8)
    rgb[packet.dead]=[55,62,70]
    return rgb,~packet.dead


def packet_from_frame(frame):
    if frame.original is None:
        raise InputError('The original event bytes must be loaded for a sensor operation.')
    if not is_packet(frame.original):
        raise InputError('This operation needs an original asynchronous event packet.')
    packet=decode(frame.original)
    if packet.shape!=frame.shape:
        raise InputError('The original event dimensions and retained image plane disagree.')
    from dataclasses import replace
    merged_dead = packet.dead | ~frame.valid
    if len(packet.data) and np.any(merged_dead[packet.data[:, 2], packet.data[:, 1]]):
        raise InputError('The retained sensor support contradicts a recorded original event.')
    return replace(packet, dead=merged_dead)


def window(packet,options):
    start=whole(options.get('start_us',packet.start_us),'Window first microsecond',packet.start_us,packet.end_us-1)
    end=whole(options.get('end_us',packet.end_us),'Window end microsecond',start+1,packet.end_us)
    return start,end,packet.select(start,end)


def arrays(packet,main,extra=None,complete=True):
    support=~packet.dead
    if complete and packet.gaps:
        support=np.zeros(packet.shape,dtype=bool)
    result={'main':np.asarray(main,dtype=float),'support':support}
    if extra:
        result.update(extra)
    return result


def event_png(packet):
    rgb,_=preview(packet)
    output=BytesIO();Image.fromarray(rgb).save(output,format='PNG')
    return output.getvalue()
