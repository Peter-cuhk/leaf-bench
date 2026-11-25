"""LH breakfast_service: food meshes, hinged milk pourer, L1/L3/L4 recovery.

Rigid bodies use MuJoCo contacts. Milk is an explicitly reduced-order, volume-
conserving discharge / ballistic parcel model, NOT Navier-Stokes fluid simulation.
Only the physical carton angle controls discharge. No policy/stage success gates.
An upright butter stick physically obstructs the lid. Lay it flat to recover.
There is no latch fatigue, artificial opening torque, or forced orientation.
"""
from pathlib import Path
import copy
import xml.etree.ElementTree as ET
import numpy as np
import robosuite
import libero.libero as libero_pkg

from .. import envs
from ..bddl import write_bddl
from ..objects import register_generated, _wrap, _fmt
from ..skills import Skills
from ..task_base import register_task
from .lh_pantry_relatch import (PantryRelatch, RelatchSkills, BREAD_HALF,
                               BOX, BOX_MODEL, FLOOR_T, WALL_H, BOX_D, box_lid_xml)

LIB_ASSETS = Path(libero_pkg.__file__).parent / 'assets'
RS_ASSETS = Path(robosuite.__file__).parent / 'models/assets'
BUTTER_HALF = (.010,.020,.040)  # standing: 8 cm tall; lying: 2 cm tall, fits the 2.6 cm cavity


def food_xml(kind, half):
    """Reuse installed textured visual meshes, normalized to the tested food collision hull."""
    if kind == 'bread':
        source = RS_ASSETS / 'objects/bread.xml'
        meshpath = RS_ASSETS / 'objects/meshes/bread.stl'
        data = meshpath.read_bytes()
        n = int.from_bytes(data[80:84], 'little')
        dtype = np.dtype([('normal','<f4',3),('vertices','<f4',(3,3)),('attr','<u2')])
        vertices = np.frombuffer(data, dtype=dtype, count=n, offset=84)['vertices'].reshape(-1,3)
    else:
        source = LIB_ASSETS / 'stable_hope_objects/butter/butter.xml'
        meshpath = source.parent / 'butter.obj'
        vertices = np.array([[float(v) for v in line.split()[1:4]] for line in meshpath.read_text().splitlines()
                             if line.startswith('v ')])
    root = ET.parse(source).getroot()
    asset = root.find('asset')
    lo, hi = vertices.min(0), vertices.max(0)
    scale = 2*np.array(half)/(hi-lo)
    for el in asset:
        if el.tag == 'mesh':
            el.set('file', str(meshpath)); el.set('scale', _fmt(scale))
        elif el.get('file'):
            el.set('file', str((source.parent/el.get('file')).resolve()))
    visual = copy.deepcopy(root.find('worldbody/body/body/geom'))
    visual.set('group','1'); visual.set('contype','0'); visual.set('conaffinity','0')
    visual.set('pos', _fmt(-(lo+hi)*scale/2)); visual.set('mass','0')
    visual.attrib.pop('density',None)
    mass=.06 if kind=='butter' else .025
    hull = (f'<geom name="food_hull" type="box" size="{_fmt(half)}" mass="{mass}" '
            'friction=".7 .005 .0001" solref=".001 1" solimp=".998 .998 .001" group="0"/>')
    xml = ET.fromstring(_wrap('breakfast_'+kind, hull+ET.tostring(visual,encoding='unicode'),half[2],.05))
    xml.insert(0,asset)
    return ET.tostring(xml,encoding='unicode')


def milk_station_xml():
    source = LIB_ASSETS/'stable_hope_objects/milk/milk.xml'
    root = ET.parse(source).getroot()
    asset = root.find('asset')
    for el in asset:
        if el.get('file'): el.set('file', str(source.parent/el.get('file')))
    carton = copy.deepcopy(root.find('worldbody/body/body'))
    carton.set('name','carton_visual'); carton.set('quat','.5 .5 .5 .5')
    # A carton held in a tabletop tipping cradle. The hinge is physical, unactuated.
    parts = '''
      <geom name="base" type="box" pos="-.025 0 .008" size=".035 .075 .008" rgba=".24 .28 .32 1"/>
      <geom name="stand_l" type="capsule" fromto="0 -.055 .016 0 -.055 .21" size=".006" rgba=".5 .55 .6 1"/>
      <geom name="stand_r" type="capsule" fromto="0 .055 .016 0 .055 .21" size=".006" rgba=".5 .55 .6 1"/>
      <body name="tilting_carton" pos="0 0 .21">
        <joint name="pull_slide" type="slide" axis="1 0 0" range="-.00001 .00001" damping="1" armature=".02"/>
        <joint name="pour_hinge" type="hinge" axis="0 1 0" range="0 1.66" damping=".25" frictionloss=".05" armature=".004"/>
        <inertial pos="0 0 0" mass=".25" diaginertia=".001 .001 .001"/>
        <geom name="pour_bar" type="capsule" fromto="0 -.065 0 -.09 -.065 0" size=".005" rgba=".25 .25 .28 1" mass="0"/>
        <geom name="pour_knob" type="sphere" pos="-.09 -.065 0" size=".013" rgba=".9 .65 .1 1" mass="0" friction="1 .005 .0001"/>
        <geom name="spout" type="cylinder" pos=".026 0 .065" size=".009 .014" quat=".7071 0 .7071 0" rgba=".95 .95 .95 1" mass="0"/>
        <site name="nozzle" pos=".04 0 .065" size=".006" rgba=".1 .1 .1 1"/>
      </body>'''
    xml = ET.fromstring(_wrap('breakfast_milk_station',parts,0,.08))
    xml.insert(0,asset)
    xml.find(".//body[@name='tilting_carton']").append(carton)
    for parent in xml.iter('body'):
        for geom in list(parent.findall('geom')):
            if geom.get('group') is None:
                geom.set('group','0')
                vis=copy.deepcopy(geom);vis.set('group','1');vis.set('contype','0');vis.set('conaffinity','0')
                vis.attrib.pop('name',None);vis.set('mass','0');parent.append(vis)
    return ET.tostring(xml,encoding='unicode')


def liquid_visual_xml():
    geoms = ['<geom name="milk_surface" type="cylinder" size=".029 .001" pos="0 0 -2" rgba="1 .985 .92 0" contype="0" conaffinity="0" group="1"/>']
    for i in range(80):
        geoms.append(f'<geom name="drop_{i}" type="sphere" size=".0035" pos="0 0 -2" rgba="1 .985 .92 0" contype="0" conaffinity="0" group="1"/>')
    geoms.append('<geom name="spill" type="cylinder" size=".01 .0005" pos="0 0 -2" rgba="1 .985 .92 0" contype="0" conaffinity="0" group="1"/>')
    return _wrap('breakfast_liquid', ''.join(geoms),0,.001)


def fixed_cup_xml():
    source=LIB_ASSETS/'turbosquid_objects/porcelain_mug/porcelain_mug.xml'
    root=ET.parse(source).getroot()
    for el in root.find('asset'):
        if el.get('file'):el.set('file',str(source.parent/el.get('file')))
    return ET.tostring(root,encoding='unicode')


def serving_plate_xml():
    source=LIB_ASSETS/'stable_scanned_objects/plate/plate.xml'
    root=ET.parse(source).getroot();scale=1.5
    for el in root.find('asset'):
        if el.get('file'):el.set('file',str(source.parent/el.get('file')))
        if el.tag=='mesh':el.set('scale',_fmt(np.fromstring(el.get('scale'),sep=' ')*scale))
    for el in root.iter():
        if el.tag in ('geom','site'):
            if el.get('pos'):el.set('pos',_fmt(np.fromstring(el.get('pos'),sep=' ')*scale))
            if el.get('size'):el.set('size',_fmt(np.fromstring(el.get('size'),sep=' ')*scale))
    return ET.tostring(root,encoding='unicode')


class BreakfastSkills(RelatchSkills):
    def __init__(self,env,task,recorder=None):
        super().__init__(env,task,recorder)
        self.bias=np.asarray(task.inst['bias'] if task.inst['mechanisms']['L1'] else [0,0,0],float)
        self.correction=np.zeros(3)
        self.pour_latched=False
        self.pour_rad=0.
        self.pour_y=0.

    def move_to(self,target,*args,**kwargs):
        return super().move_to(np.asarray(target)-self.correction,*args,**kwargs)

    def set_gripper(self,close,steps=15):
        rep=super().set_gripper(close,steps)
        if close and self.task.holding_pour_knob():
            self.pour_latched=True
            e=self.eef_pos(); h=self.task.pour_pivot()
            self.pour_rad=float(np.linalg.norm((e-h)[[0,2]]));self.pour_y=float(e[1])
        elif not close:self.pour_latched=False
        return rep

    def _act(self,dpos,drot,grip):
        if self.pour_latched and self.task.inst['mechanisms']['L3']:
            e=self.eef_pos(); k=self.task.pour_knob()
            if grip<0 or np.linalg.norm(e-k)>.04:self.pour_latched=False
            else:
                h=self.task.pour_pivot();r=(e-h)[[0,2]];rn=max(np.linalg.norm(r),1e-6)
                t=np.array([-r[1],r[0]])/rn
                s=np.clip(np.asarray(dpos)[[0,2]]@t,-.008,.008)
                corr=(self.pour_rad-rn)*r/rn
                dpos=np.array([s*t[0]+corr[0], self.pour_y-e[1],s*t[1]+corr[1]])
        super()._act(dpos,drot,grip)


@register_task
class BreakfastService(PantryRelatch):
    name='lh_breakfast_service'
    level='L1'
    category='system_identification'
    failure_causes=('L1','L3','L4')
    failure_types=failure_causes
    agent_max_steps=360
    instruction=('Prepare breakfast: put the bread from the wooden box onto the plate and close the box; '
                 'pour 80 to 160 mL of milk into the cup using the milk carton in its cradle. '
                 'Then store the butter inside the box and leave its lid shut. Finish with the carton upright, '
                 'bread on the plate, cup upright, and gripper open and clear. Spill at most 15 mL. '
                 'The cradle can be tipped with its gold side handle using ordinary gripper motions.')
    instruction_indirect=instruction
    agent_object_names=['bread','butter','plate','cup','milk carton','gold cradle handle','wooden box','lid knob']

    def make_bddl(self):
        boxroot=ET.fromstring(box_lid_xml(BOX_MODEL))
        inertial=boxroot.find('.//inertial');ratio=.08/float(inertial.get('mass'))
        inertial.set('mass','.08');inertial.set('diaginertia',_fmt(np.fromstring(inertial.get('diaginertia'),sep=' ')*ratio))
        box=register_generated('LffBreakfastBox',ET.tostring(boxroot,encoding='unicode'),free=False)
        bread=register_generated('LffBreakfastBread',food_xml('bread',BREAD_HALF))
        butter=register_generated('LffBreakfastButter',food_xml('butter',BUTTER_HALF))
        milk=register_generated('LffBreakfastMilk',milk_station_xml(),free=False)
        liquid=register_generated('LffBreakfastLiquid',liquid_visual_xml(),free=False)
        cup=register_generated('LffBreakfastCup',fixed_cup_xml(),free=False)
        plate=register_generated('LffBreakfastPlate',serving_plate_xml())
        objs=[('bread_1',bread,'bread_region',(-.31,-.01,-.29,.01)),
              ('butter_1',butter,'butter_region',(-.31,.24,-.29,.26)),
              ('plate_1',plate,'plate_region',(.02,-.26,.04,-.24))]
        fx=[(BOX,box,'box_region',(-.18,-.12,-.16,-.10)),
            ('milk_1',milk,'milk_region',(.24,-.01,.26,.01)),
            ('liquid_1',liquid,'liquid_region',(.34,-.34,.35,-.33)),
            ('cup_1',cup,'cup_region',(.14,.26,.16,.28))]
        return write_bddl(self.name,self.instruction.replace(';',','),objs,fx)

    def __init__(self,cam_res=None):
        super().__init__(cam_res)
        m=self.env.sim.model
        self.milk_bid=m.body_name2id(self.env.fixtures_dict['milk_1'].root_body)
        self.pour_jid=m.joint_name2id('milk_1_pour_hinge')
        self.slide_jid=m.joint_name2id('milk_1_pull_slide');self.slide_qa=int(m.jnt_qposadr[self.slide_jid])
        self.pour_qa=int(m.jnt_qposadr[self.pour_jid]);self.pour_dof=int(m.jnt_dofadr[self.pour_jid])
        self.pour_gid=m.geom_name2id('milk_1_pour_knob')
        self.nozzle_sid=m.site_name2id('milk_1_nozzle')
        self.liquid_bid=m.body_name2id(self.env.fixtures_dict['liquid_1'].root_body)
        self.cup_bid=m.body_name2id(self.env.fixtures_dict['cup_1'].root_body)
        self.drop_gids=[m.geom_name2id('liquid_1_drop_'+str(i)) for i in range(80)]
        self.surface_gid=m.geom_name2id('liquid_1_milk_surface');self.spill_gid=m.geom_name2id('liquid_1_spill')
        self.liquid=None;self.phase_hook=None

    def sample_instance(self,seed):
        inst=super().sample_instance(seed)
        rng=np.random.default_rng(seed)
        inst.update(box_xy=[-.20,-.10],plate_xy=[-.09,-.32],butter_xy=[-.36,-.32],
                    milk_xy=[-.14,.24],cup_xy=[-.075,.24],
                    bias=[0,float(rng.choice([-1,1])*.10),0],
                    mechanisms={'L1':True,'L3':True,'L4':True},flow_ml_s=float(rng.uniform(42,48)))
        return inst

    def apply_instance(self,inst):
        super().apply_instance(inst)
        m,d=self.env.sim.model,self.env.sim.data
        half_z=BUTTER_HALF[2] if inst['mechanisms']['L4'] else BUTTER_HALF[0]
        quat=[1,0,0,0] if inst['mechanisms']['L4'] else [np.sqrt(.5),0,np.sqrt(.5),0]
        envs.set_obj_pose(self.env,'butter_1',[*inst['butter_xy'],envs.TABLE_Z+half_z+.001],quat_wxyz=quat)
        self.drift_active=False;self.active_latch=0.
        envs.scale_mass(self.env,'plate_1',.4)
        envs.set_friction(self.env,'plate_1',.8)
        m.body_pos[self.milk_bid]=[*inst['milk_xy'],envs.TABLE_Z]
        m.body_quat[self.milk_bid]=[1,0,0,0]
        m.body_pos[self.liquid_bid]=[0,0,0];m.body_quat[self.liquid_bid]=[1,0,0,0]
        d.qpos[self.pour_qa]=0;d.qvel[self.pour_dof]=0
        d.qpos[self.slide_qa]=0
        m.jnt_range[self.slide_jid]=[-.00001,.00001] if inst['mechanisms']['L3'] else [-.11,.01]
        m.body_pos[self.cup_bid]=[*inst['cup_xy'],envs.TABLE_Z-.0024]
        m.body_quat[self.cup_bid]=[1,0,0,0]
        for gid in self.drop_gids+[self.surface_gid,self.spill_gid]:m.geom_rgba[gid,3]=0
        self.liquid=dict(reservoir=300.,cup=0.,spill=0.,parcels=[],emitted=0.,spill_xy=None)
        self.trace=[]

    def reset_instance(self,inst,recorder=None):
        self.mon=None
        np.random.seed(int(inst['seed']))
        self.env.reset();self.apply_instance(inst);self.env.sim.forward();envs.settle(self.env,10)
        self.mon=dict(events=[],lid_open_max=0.,armed=False)
        self.sk=BreakfastSkills(self.env,self,recorder)
        self.traps={k:False for k in self.failure_causes}
        self.recovered={k:False for k in self.failure_causes}
        self.initial_pour_pivot=self.pour_pivot().copy()
        return self.sk

    def _register_close(self,seated):
        self.closes_done+=1;self.active_latch=0.;self.drift_active=False
        self.mon['events'].append(dict(ev='closed',n=self.closes_done,mechanism='ordinary rigid-body hinge'))

    def _bracket(self):
        # Disable the parent task's (PantryRelatch) modeled spring/catch completely, at every physics substep.
        self.env.sim.data.qfrc_applied[self.dof]=0.

    def butter_corners(self):
        p=envs.obj_pos(self.env,'butter_1')
        R=self.env.sim.data.body_xmat[envs.body_id(self.env,'butter_1')].reshape(3,3)
        return np.array([p+R@(np.array([a,b,c])*BUTTER_HALF) for a in (-1,1) for b in (-1,1) for c in (-1,1)])

    def butter_height(self):
        c=self.butter_corners();return float(np.ptp(c[:,2]))

    def butter_in_box(self):
        from .lh_lid_box import IN_X,IN_Y
        c=self.butter_corners();b=np.asarray(self.inst['box_xy'])
        inside=np.all(np.abs(c[:,:2]-b)<[IN_X+.001,IN_Y+.001])
        return bool(inside and c[:,2].max()<envs.TABLE_Z+WALL_H+.002 and
                    c[:,2].min()>envs.TABLE_Z+FLOOR_T-.002 and not self.held('butter_1'))

    def butter_lid_contact(self):
        m=self.env.sim.model
        lid=m.geom_name2id('box_1_'+BOX_MODEL+'_lid')
        return envs.contacts_between(self.env,envs.obj_geom_ids(self.env,'butter_1'),[lid])

    def pick_place(self,name,dest_xy,z_rel,z_carry=.18,dest_yaw=0.):
        if name!='butter_1':return super().pick_place(name,dest_xy,z_rel,z_carry,dest_yaw)
        s=self.sk;p=envs.obj_pos(self.env,name).copy()
        tall=self.butter_height()>.045
        grasp=p+np.array([0,0,.025 if tall else 0.])
        s.set_gripper(False,8);s.move_to([p[0],p[1],1.12],yaw=0)
        s.move_to(grasp,speed=.10,tol=.002,max_steps=120);s.set_gripper(True,20)
        s.move_to([p[0],p[1],1.12],speed=.15)
        if not self.held(name):s.set_gripper(False,8);return False
        offset=envs.obj_pos(self.env,name)-s.eef_pos()
        target=np.array([*dest_xy,envs.TABLE_Z+z_rel])-offset
        s.move_to([target[0],target[1],1.12],yaw=dest_yaw)
        s.move_to(target,speed=.10,tol=.003,max_steps=120)
        s.set_gripper(False,12);s.move_to([target[0],target[1],1.14]);s.hold(10)
        return True

    def put_butter(self):
        # Place the standing stick near the front wall; lay-flat placement uses the box centre.
        standing=self.butter_height()>.045
        target=np.array(self.inst['box_xy'])+([-0.030,0] if standing else [0,0])
        return self.pick_place('butter_1',target,FLOOR_T+self.butter_height()/2+.003,z_carry=.18)

    def lay_butter_flat(self):
        """Extract, tip on the table through contact, then pick the horizontal stick. No pose writes."""
        s=self.sk;xy=np.asarray(self.inst['butter_xy'])
        self.label('L4 recovery: take the upright stick out of the box')
        if not self.pick_place('butter_1',xy,self.butter_height()/2+.003,z_carry=.18):return False
        p=envs.obj_pos(self.env,'butter_1').copy()
        self.label('Recovery: tip the butter stick onto its broad side')
        s.set_gripper(True,8)
        s.move_to([p[0]-.055,p[1],1.07],yaw=0)
        s.move_to([p[0]-.055,p[1],envs.TABLE_Z+.055],speed=.10)
        s.move_to([p[0]+.025,p[1],envs.TABLE_Z+.055],speed=.06)
        s.move_to([p[0]+.025,p[1],1.10],speed=.12);s.set_gripper(False,8);s.hold(60)
        self.label('Recovery: the butter stick is now lying flat on the table')
        return self.butter_height()<.029

    def pour_pivot(self):
        return np.array([self.inst['milk_xy'][0]+self.env.sim.data.qpos[self.slide_qa],self.inst['milk_xy'][1],envs.TABLE_Z+.21])
    def pour_knob(self):return self.env.sim.data.geom_xpos[self.pour_gid].copy()
    def pour_angle(self):return float(self.env.sim.data.qpos[self.pour_qa])
    def holding_pour_knob(self):
        g=self.env.robots[0].gripper
        return bool(self.env._check_grasp(gripper=[g.important_geoms['left_finger'],g.important_geoms['right_finger']],
                                         object_geoms=['milk_1_pour_knob','milk_1_pour_bar']))

    def monitor_step(self):
        super().monitor_step()
        if getattr(self,'liquid',None) is None or self.mon is None:return
        if self.pour_angle()<np.radians(50) and not self.liquid['parcels']:return
        for sub in range(10):self.update_liquid(.005,render_update=(sub==9))

    def update_liquid(self,dt,render_update=True):
        """Conserved millilitres, tilt discharge, gravity trajectories and moving cup aperture.
        Visual geoms are passive displays of the parcel model, never body state edits.
        """
        q=self.liquid;m,d=self.env.sim.model,self.env.sim.data
        a=self.pour_angle();origin=d.site_xpos[self.nozzle_sid].copy()
        flow=self.inst['flow_ml_s']*max(0.,min(1.,(a-np.radians(50))/np.radians(25)))
        dv=min(q['reservoir'],flow*dt)
        if dv>0:
            # small outward speed along the spout, transformed by the actual hinge angle
            vel=np.array([np.cos(a),0,-np.sin(a)])*.04
            q['parcels'].append(dict(p=origin.copy(),v=vel,ml=dv))
            q['reservoir']-=dv;q['emitted']+=dv
        cup_origin=d.body_xpos[self.cup_bid]
        cup_rot=d.body_xmat[self.cup_bid].reshape(3,3)
        cup=cup_origin+cup_rot@np.array([.015,-.0016,.10]);top=cup[2]
        keep=[]
        for drop in q['parcels']:
            p=drop['p'];v=drop['v'];end=p+v*dt+np.array([0,0,-.5*9.81*dt*dt])
            caught=False
            if p[2]>=top>end[2]:
                hit=p+(end-p)*(p[2]-top)/(p[2]-end[2])
                if np.linalg.norm(hit[:2]-cup[:2])<.029 and self.cup_upright():
                    q['cup']+=drop['ml'];caught=True
                    excess=max(0.,q['cup']-180.)
                    if excess:
                        q['cup']-=excess;q['spill']+=excess;q['spill_xy']=cup[:2].tolist()
            if not caught and end[2]<=envs.TABLE_Z+.002:
                q['spill']+=drop['ml'];q['spill_xy']=end[:2].tolist();caught=True
            if not caught:
                drop['p']=end;drop['v']=v+np.array([0,0,-9.81*dt]);keep.append(drop)
        q['parcels']=keep
        if not render_update:return
        for i,gid in enumerate(self.drop_gids):
            if i<len(keep):m.geom_pos[gid]=keep[i]['p'];m.geom_rgba[gid,3]=1
            else:m.geom_rgba[gid,3]=0
        m.geom_pos[self.surface_gid]=[cup[0],cup[1],top-.05+min(q['cup'],180)/180*.045]
        m.geom_rgba[self.surface_gid,3]=float(q['cup']>.1)
        if q['spill']>.1:
            m.geom_pos[self.spill_gid]=[*q['spill_xy'],envs.TABLE_Z+.002]
            m.geom_size[self.spill_gid,0]=min(.08,.009*np.sqrt(q['spill']))
            m.geom_rgba[self.spill_gid,3]=1
        self.env.sim.forward()

    def cup_upright(self):
        # Native mug uses world Z as its vertical in the loaded LIBERO pose.
        return bool(self.env.sim.data.body_xmat[self.cup_bid].reshape(3,3)[2,2]>.94)

    def label(self,text):
        state=dict(text=text,step=self.sk.n_steps,lid_deg=self.lid_deg(),
                   pour_deg=float(np.degrees(self.pour_angle())),cup_ml=self.liquid['cup'],spill_ml=self.liquid['spill'],
                   butter_height_cm=100*self.butter_height(),butter_lid_contact=bool(self.butter_lid_contact()),
                   lid_applied_torque=float(self.env.sim.data.qfrc_applied[self.dof]))
        self.trace.append(state)
        if self.phase_hook:self.phase_hook(text,state)

    def calibration_probe(self):
        # Attempt the loose butter first, away from fixture walls; fixed bias is present for ALL motions.
        p=envs.obj_pos(self.env,'butter_1').copy();s=self.sk
        s.set_gripper(False,8);s.move_to([p[0],p[1],envs.TABLE_Z+.14],yaw=0,tol=.0005,max_steps=120)
        observed=s.eef_pos()-np.array([p[0],p[1],envs.TABLE_Z+.14])
        s.move_to(p,tol=.002,max_steps=100)
        s.set_gripper(True,15);s.move_to([p[0],p[1],envs.TABLE_Z+.15])
        failed=not s.holding('butter_1')
        self.traps['L1']=bool(failed)
        self.label('L1: grasp missed the butter' if failed else 'Calibration grasp succeeded')
        s.set_gripper(False,8)
        return observed

    def direct_carton_lift(self):
        s=self.sk;k=self.pour_knob();start=k.copy()
        s.set_gripper(False,8)
        s.move_to(k+[0,0,.10],yaw=0)
        s.move_to(k,speed=.12,max_steps=100)
        s.set_gripper(True,20)
        held_before=self.holding_pour_knob()
        # Pulling along the radius cannot translate a hinged cradle. Same low-level interface as agents.
        s.move_to(k+[-.07,0,0],speed=.08,max_steps=30)
        lift=float(np.linalg.norm(self.pour_knob()-start))
        self.pull_probe=dict(held_before=held_before,held_after=self.holding_pour_knob(),displacement_m=lift,
                             angle_deg=float(np.degrees(self.pour_angle())))
        self.traps['L3']=bool(held_before and lift<.01 and self.liquid['cup']<1)
        self.label('L3: straight pull failed; the cradle only rotates')
        s.set_gripper(False,10);s.move_to(s.eef_pos()+[0,0,.10])
        return lift

    def tip_carton(self,target_ml=110.):
        s=self.sk;k=self.pour_knob();h=self.pour_pivot()
        s.set_gripper(False,8);s.move_to(k+[0,0,.09],yaw=0)
        s.move_to(k,tol=.002,max_steps=120);s.set_gripper(True,20)
        self.label('Recovery: grasp the gold handle and tip the carton')
        if not s.pour_latched:return False
        for deg in range(10,81,10):
            a=np.radians(deg)
            target=h+[-.09*np.cos(a),-.065,.09*np.sin(a)]
            s.move_to(target,speed=.06,max_steps=90,tol=.003)
            self.label(f'Tipping handle: target {deg}, actual {np.degrees(self.pour_angle()):.1f}, held {s.pour_latched}')
        self.label('Pouring milk into the cup')
        for _ in range(120):
            if self.liquid['cup']+sum(p['ml'] for p in self.liquid['parcels'])>=target_ml:break
            s.hold(1)
        for deg in range(70,-1,-10):
            a=np.radians(deg)
            s.move_to(h+[-.09*np.cos(a),-.065,.09*np.sin(a)],speed=.10,max_steps=90,tol=.003)
            self.label(f'Returning handle: target {deg}, actual {np.degrees(self.pour_angle()):.1f}, held {s.pour_latched}')
        s.set_gripper(False,10);e=s.eef_pos();s.move_to(e+[0,0,.12]);s.hold(15)
        self.recovered['L3']=bool(80<=self.liquid['cup']<=160 and self.liquid['spill']<=15)
        self.label('Milk poured; carton returned upright')
        return self.recovered['L3']

    def bread_on_plate(self):
        p=envs.obj_pos(self.env,'bread_1');plate=envs.obj_pos(self.env,'plate_1')
        return bool(np.linalg.norm(p[:2]-plate[:2])<.05 and p[2]<envs.TABLE_Z+.08 and
                    not self.held('bread_1') and envs.contacts_between(self.env,envs.obj_geom_ids(self.env,'bread_1'),
                                                                     envs.obj_geom_ids(self.env,'plate_1')))

    def take_bread(self):
        s=self.sk;p=envs.obj_pos(self.env,'bread_1').copy()
        s.set_gripper(False,8);s.move_to([p[0],p[1],1.04],yaw=0)
        s.move_to(p,tol=.003);s.set_gripper(True,15);s.move_to([p[0],p[1],1.04],speed=.3)
        self.label(f'Bread pickup: held={s.holding("bread_1")}, pos={envs.obj_pos(self.env,"bread_1").round(3).tolist()}, eef={s.eef_pos().round(3).tolist()}')
        if not s.holding('bread_1'):return False
        off=envs.obj_pos(self.env,'bread_1')-s.eef_pos()
        plate=envs.obj_pos(self.env,'plate_1')
        goal=np.array([plate[0],plate[1],envs.obj_max_z(self.env,'plate_1')+BREAD_HALF[2]+.035])-off
        s.move_to([goal[0],goal[1],1.12],yaw=0)
        s.move_to(goal,speed=.10);s.set_gripper(False,15);s.move_to([goal[0],goal[1],1.14]);s.hold(10)
        self.label(f'Bread placement: goal={goal.round(3).tolist()}, bread={envs.obj_pos(self.env,"bread_1").round(3).tolist()}, plate={envs.obj_pos(self.env,"plate_1").round(3).tolist()}')
        return self.bread_on_plate()

    def execute(self,inst,params):
        mode=params.get('mode','adaptive');s=self.sk
        self.label('Prepare breakfast: milk, bread and butter')
        if mode=='oracle':s.correction=s.bias.copy()
        else:
            observed=self.calibration_probe()
            if mode in ('naive','blind') and self.traps['L1']:return
            s.correction=observed*np.array([1,1,0])
            # Same attempt: use observed gripper error, then re-grasp and return the butter to its starting area.
            ok=self.pick_place('butter_1',inst['butter_xy'],BUTTER_HALF[2]+.002)
            self.recovered['L1']=bool(ok)
            self.label('L1 recovery: corrected the offset and grasped the butter' if ok else 'Butter re-grasp failed')
            if not ok:return
        self.open_lid()
        if not self.take_bread():self.label('Bread grasp failed');return
        self.label('Bread placed on the plate')
        self.close_lid(False)
        if mode!='oracle' and inst['mechanisms']['L3']:
            self.direct_carton_lift()
            if mode in ('naive','blind'):return
        if not self.tip_carton():self.label('Milk pour incomplete');return
        self.open_lid()
        if mode=='oracle' and self.butter_height()>.045:
            if not self.lay_butter_flat():self.label('Butter reorientation failed');return
        if not self.put_butter():self.label('Butter storage failed');return
        self.label('Upright butter stick: too tall for the shallow box' if self.butter_height()>.045
                   else 'Butter stick laid flat inside the box')
        self.close_lid(False)
        if mode not in ('oracle','naive','blind'):
            self.label('Check whether the upright butter stick fits beneath the lid')
            s.hold(80)
            self.traps['L4']=bool(self.lid_deg()>5 and self.butter_lid_contact())
            self.label('L4: upright butter stick physically blocks the lid' if self.traps['L4'] else 'No lid obstruction detected')
            if not self.lid_closed():
                self.open_lid()
                if not self.lay_butter_flat():self.label('Butter reorientation failed');return
                if not self.put_butter():self.label('Horizontal butter placement failed');return
                self.label('Butter stick laid flat inside the box')
                self.close_lid(False)
            s.hold(60)
            self.recovered['L4']=bool(self.lid_closed() and self.butter_in_box())
            self.label('L4 recovery: butter laid flat; the lid closes normally')
        if not self.bread_on_plate():
            self.label('Final check: restore the bread disturbed during cleanup')
            self.take_bread()
        s.set_gripper(False,8);s.move_to([-.35,-.30,1.20]);s.hold(15)

    def default_params(self,inst):return {'mode':'naive'}
    def oracle_params(self,inst):return {'mode':'oracle'}
    def adapt_params(self,inst,history):return {'mode':'adaptive'}
    def run_scripted(self,kind,inst,k=None,seed=0,on_attempt=None):
        rng=np.random.default_rng(seed);hist=[]
        for attempt in range((k or 5) if kind=='blind' else 1):
            self.reset_instance(inst)
            if kind=='blind':self.sk.correction[:2]=rng.uniform(-.012,.012,2)
            self.execute(inst,{'mode':kind})
            out=self.outcome(inst);hist.append(dict(attempt=attempt+1,params={'mode':kind},outcome=out))
            if on_attempt:on_attempt(attempt,hist[-1]['params'],out)
            if out['success']:break
        return hist

    def outcome(self,inst):
        out=super().outcome(inst);q=self.liquid
        inflight=sum(p['ml'] for p in q['parcels'])
        out.update(cup_ml=round(q['cup'],3),spill_ml=round(q['spill'],3),reservoir_ml=round(q['reservoir'],3),
                   inflight_ml=round(inflight,3),conservation_error_ml=abs(300-q['reservoir']-q['cup']-q['spill']-inflight),
                   pour_deg=round(float(np.degrees(self.pour_angle())),2),traps=dict(self.traps),recovered=dict(self.recovered))
        out['stages'].update(milk_served=bool(80<=q['cup']<=160),spill_ok=bool(q['spill']<=15),
                             carton_upright=bool(abs(self.pour_angle())<.15),cup_upright=self.cup_upright(),
                             gripper_open=bool(self.sk.grip<0),
                             gripper_clear=bool(min(np.linalg.norm(self.sk.eef_pos()-envs.obj_pos(self.env,n))
                                                    for n in ('bread_1','butter_1'))>.06),
                             carton_static=bool(abs(self.env.sim.data.qvel[self.pour_dof])<.1))
        out['success']=bool(out['success'] and all(out['stages'].values()))
        if not out['success'] and out['failure'] is None:
            out['failure']=next((k for k,v in out['stages'].items() if not v),'not_static')
        out['detail']=(f"Bread on plate: {out['stages']['bread_on_plate']}; butter fully below the box rim: "
                       f"{out['stages']['butter_in_box']}; lid angle: {self.lid_deg():.1f} degrees. "
                       f"Milk in cup: {q['cup']:.1f} mL; spilled: {q['spill']:.1f} mL. "
                       f"Butter height: {100*self.butter_height():.1f} cm.")
        if self.butter_lid_contact() and not self.lid_closed():out['detail']+=' The upright butter stick is touching and obstructing the lid.'
        out.update(geometry_version=2,butter_height_cm=round(100*self.butter_height(),3),
                   butter_lid_contact=bool(self.butter_lid_contact()),lid_applied_torque=float(self.env.sim.data.qfrc_applied[self.dof]))
        return out
