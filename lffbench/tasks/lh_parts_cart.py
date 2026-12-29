"""Composite task: physical tool retrieval, loading regression and asymmetric cart transport.

Only reset_instance/apply_instance position objects; all reference actions use the public motion skills.
"""
import copy
import numpy as np
from .. import envs
from ..bddl import write_bddl
from ..objects import register_generated, box_xml
from ..task_base import register_task
from .l3_tool import (UnderTableTool, low_table_xml, stick_xml, CUBE_HALF,
                      HANDLE_HALF, TOP_HALF)
from .l7_offcenter_push import (OffcenterPush, PushSkills, long_box_xml, rect_frame_xml,
                               HALF, MASS, MU, BOX, _rot)


class CartSkills(PushSkills):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.robot_commands=0
    def move_to(self,*args,**kwargs):
        self.robot_commands+=1
        return super().move_to(*args,**kwargs)
    def set_gripper(self,*args,**kwargs):
        self.robot_commands+=1
        return super().set_gripper(*args,**kwargs)


@register_task
class PartsCart(UnderTableTool):
    name = 'lh_parts_cart'
    level = 'L4'
    category = 'geometry_inference'
    failure_causes = ('L4', 'L2', 'L5')
    capabilities = ('Perceive', 'Reason', 'Plan', 'Restore')
    protocol = 'cross'
    agent_max_steps = 180
    instruction = ('Use the wooden tool to retrieve the red part from under the low glass table. '
                   'Load the red and blue parts on the two marks on the brown transport platform, '
                   'then push the loaded platform with the closed gripper completely into the green parking area. '
                   'At the end both parts must still be on their marks, and the gripper must be open and clear.')
    instruction_indirect = instruction

    def make_bddl(self):
        cube = register_generated('LffPartsCartRed', box_xml('lff_parts_cart_red', (CUBE_HALF,)*3,(.85,.12,.12,1), density=300))
        blue = register_generated('LffPartsCartBlue', box_xml('lff_parts_cart_blue', (CUBE_HALF,)*3,(.1,.2,.85,1), density=300))
        stick_xml_text=stick_xml('lff_parts_cart_stick').replace('size="0.00800 0.02500 0.01000"','size="0.00800 0.00800 0.01000"')
        stick = register_generated('LffPartsCartStick', stick_xml_text)
        table_xml=low_table_xml('lff_parts_cart_table')
        # Wider roof with legs outside the blocked cube's x-exit lane. This prevents a panel failure
        # trapping the cube against a corner leg, which the standalone under-table task does not test in-attempt.
        table_xml=table_xml.replace('size="0.06000 0.06000 0.00500"','size="0.06000 0.07500 0.00500"')
        for sx in (-.052,.052):
            for sy in (-.052,.052):
                table_xml=table_xml.replace(f'pos="{sx:.5f} {sy:.5f} 0.03500"',f'pos="{sx:.5f} {np.sign(sy)*.067:.5f} 0.03500"')
        table = register_generated('LffPartsCartTable', table_xml, free=False)
        xml=long_box_xml('lff_parts_cart_platform')
        marks=''.join(f'<geom type="box" pos="0 {y} {HALF[2]+.0006}" size=".022 .022 .0003" rgba="{color}" contype="0" conaffinity="0" group="1" />' for y,color in [(-.03,'.9 .4 .4 1'),(.03,'.4 .5 .9 1')])
        xml=xml.replace('      </body>',marks+'      </body>',1)
        cart = register_generated('LffPartsCartPlatform', xml)
        zone = register_generated('LffPartsCartZone', rect_frame_xml('lff_parts_cart_zone'), free=False)
        # Inertial/shape match existing off-centre box, with purely visual cargo marks.
        objs=[('cube_1',cube,'red_region',(-.31,-.26,-.29,-.24)),
              ('blue_1',blue,'blue_region',(-.31,.24,-.29,.26)),
              ('stick_1',stick,'stick_region',(-.01,-.36,.01,-.34)),
              ('box_1',cart,'cart_region',(.19,.24,.21,.26))]
        fx=[('lowtable_1',table,'table_region',(.19,-.11,.21,-.09)),
            ('zone_1',zone,'zone_region',(.19,.39,.21,.41))]
        return write_bddl(self.name,self.instruction,objs,fx)

    def sample_instance(self, seed):
        # Tool geometry is inherited; put transport in the other half of the same tabletop.
        rng=np.random.default_rng(seed)
        base=super().sample_instance(seed)
        base.update(side=-1, pane_side=1, table_xy=[-.08,-.08],cube_xy=[-.08,-.08],
                    stick_xy=[-.08,-.34],stick_yaw=np.pi/2,
                    box_xy=[-.25,.24],target_dist=.16,
                    com_offset=float(rng.choice([-1,1])*rng.uniform(.05,.065)),
                    traps=dict(L4=True,L2=True,L5=True))
        base['bin_xy']=[-.25,.24]  # inherited observe() only; no bin fixture.
        return base

    def target_xy(self, inst):
        return np.array([inst['box_xy'][0]+inst['target_dist'],inst['box_xy'][1]])

    def apply_instance(self, inst):
        self.inst=inst
        m=self.env.sim.model
        bid,_=self._fixture('lowtable_1')
        m.body_pos[bid]=[*inst['table_xy'],envs.TABLE_Z]
        for g,sy in self._panes():
            on=inst['traps']['L4'] and sy==inst['pane_side']
            m.geom_contype[g]=m.geom_conaffinity[g]=int(on)
        envs.set_obj_pose(self.env,'cube_1',[*inst['cube_xy'],envs.TABLE_Z+CUBE_HALF+.0005])
        envs.set_obj_pose(self.env,'blue_1',[-.30,.04,envs.TABLE_Z+CUBE_HALF+.0005])
        envs.set_obj_pose(self.env,'stick_1',[*inst['stick_xy'],envs.TABLE_Z+HANDLE_HALF[2]+.0005],yaw=inst['stick_yaw'])
        bid=envs.body_id(self.env,BOX)
        m.body_mass[bid]=MASS
        m.body_ipos[bid]=[0,inst['com_offset'] if inst['traps']['L5'] else 0,0]
        for g in range(m.ngeom):
            if m.geom_bodyid[g]==bid and (np.allclose(m.geom_rgba[g,:3],[.9,.4,.4]) or np.allclose(m.geom_rgba[g,:3],[.4,.5,.9])):
                m.geom_pos[g,1]=np.sign(m.geom_pos[g,1])*(.03 if inst['traps']['L2'] else .07)
        envs.refit_bounds(self.env,bid)
        envs.set_friction(self.env,BOX,MU)
        envs.set_obj_pose(self.env,BOX,[*inst['box_xy'],envs.TABLE_Z+HALF[2]+.001])
        zb=m.body_name2id(self.env.fixtures_dict['zone_1'].root_body)
        m.body_pos[zb]=[*self.target_xy(inst),envs.TABLE_Z+.0002]

    def reset_instance(self, inst, recorder=None):
        self.loadmon=None
        self._mon=None
        self.env.reset();self.apply_instance(inst);self.env.sim.forward();envs.settle(self.env,15)
        self.sk=CartSkills(self.env,recorder=recorder,target=self.target_xy(inst))
        self._start_monitor()
        self.loadmon=dict(states=[False,False],count=[0,0],ever=[False,False],lost=[False,False],events=[],loaded=False,departed_unloaded=False,load_step=None,departure_step=None,last_robot_touch=[-10000,-10000])
        self.ncmd=0;self.budget=None
        return self.sk

    def mark(self,i):
        p,yaw=self.sk._box_pose() if self.sk else (envs.obj_pos(self.env,BOX),0.)
        spacing=.03 if self.inst['traps']['L2'] else .07
        return p[:2]+_rot(yaw)@np.array([0.,(-spacing,spacing)[i]])

    def cargo_ok(self,i):
        obj=('cube_1','blue_1')[i]
        p=envs.obj_pos(self.env,obj); bp=envs.obj_pos(self.env,BOX)
        return bool(np.linalg.norm(p[:2]-self.mark(i))<.018 and
                    abs(p[2]-(bp[2]+HALF[2]+CUBE_HALF))<.012 and not self.sk.holding(obj))

    def _monitor_step(self):
        super()._monitor_step()
        mon=getattr(self,'loadmon',None)
        if mon is None:return
        robot=set(envs.robot_geom_ids(self.env))
        for i,obj in enumerate(('cube_1','blue_1')):
            geoms=set(envs.obj_geom_ids(self.env,obj))
            for c in self.env.sim.data.contact[:self.env.sim.data.ncon]:
                if (c.geom1 in robot and c.geom2 in geoms) or (c.geom2 in robot and c.geom1 in geoms):
                    mon['last_robot_touch'][i]=self.sk.n_steps
            now=self.cargo_ok(i)
            if now==mon['states'][i]:mon['count'][i]=0;continue
            mon['count'][i]+=1
            if mon['count'][i]<5:continue
            mon['count'][i]=0;mon['states'][i]=now
            ev='restored' if now and mon['lost'][i] else 'achieved' if now else 'lost'
            if now:mon['ever'][i]=True
            else:
                mon['lost'][i]=True
                if np.linalg.norm(envs.obj_pos(self.env,BOX)[:2]-self.inst['box_xy'])<.025:
                    mon['loaded']=False
                    mon['load_step']=None
            mon['events'].append(dict(step=self.sk.n_steps,pred=('red','blue')[i],event=ev,
                                      cart_displacement=float(np.linalg.norm(envs.obj_pos(self.env,BOX)[:2]-self.inst['box_xy'])),
                                      cause='robot' if self.sk.n_steps-mon['last_robot_touch'][i]<=20 else 'other'))
        displacement=np.linalg.norm(envs.obj_pos(self.env,BOX)[:2]-self.inst['box_xy'])
        if all(mon['states']) and displacement<.02 and not mon['loaded']:
            mon['loaded']=True
            mon['load_step']=self.sk.n_steps
        if displacement>.03 and mon['departure_step'] is None:
            mon['departure_step']=self.sk.n_steps
            if not mon['loaded']:mon['departed_unloaded']=True

    def pick_place(self,obj,xy,yaw=0.):
        sk=self.sk;p=envs.obj_pos(self.env,obj)
        sk.set_gripper(False,steps=10)
        sk.move_to([p[0],p[1],envs.TABLE_Z+.18],yaw=0. if obj=='cube_1' and self.under_table(margin=.08) else yaw)
        sk.move_to([p[0],p[1],p[2]-.004],speed=.10,tol=.002)
        sk.set_gripper(True,steps=15)
        held=sk.holding(obj)
        sk.move_to([p[0],p[1],envs.TABLE_Z+.20],speed=.15)
        if held:
            sk.move_to([xy[0],xy[1],envs.TABLE_Z+.20],yaw=yaw)
            bp=envs.obj_pos(self.env,BOX)
            sk.move_to([xy[0],xy[1],bp[2]+HALF[2]+CUBE_HALF-.003],speed=.06,tol=.002)
            sk.set_gripper(False,steps=15)
            sk.move_to([xy[0],xy[1],envs.TABLE_Z+.22],speed=.15)
        return bool(held)

    def load(self, careful=True):
        self.pick_place('cube_1',self.mark(0),np.pi/2)
        # Open fingers along y at the adjacent mark can knock the already loaded red cube.
        yaw=np.pi/2 if careful else 0.
        self.pick_place('blue_1',self.mark(1),yaw)

    def repair_load(self):
        for _ in range(3):
            for i,o in enumerate(('cube_1','blue_1')):
                if not self.cargo_ok(i):self.pick_place(o,self.mark(i),np.pi/2)

    def transport(self,c=0.,repair=False):
        # Call existing push controller on this same environment; no independent rollout stitching.
        if not repair:
            return OffcenterPush.execute(self,self.inst,dict(c=c))
        if repair:
            # Original feedback-driven corrector calls self.execute for its initial push.
            self._transport_only=True
            try:OffcenterPush.adaptive_attempt(self,self.inst,c)
            finally:self._transport_only=False

    _cmd=OffcenterPush._cmd
    _sim_used=OffcenterPush._sim_used
    _push_at=OffcenterPush._push_at
    bracket=OffcenterPush.bracket
    _front_runup=staticmethod(OffcenterPush._front_runup)
    STEP=OffcenterPush.STEP;YAW_OK=OffcenterPush.YAW_OK
    GAIN0=OffcenterPush.GAIN0;SAFE_V=OffcenterPush.SAFE_V

    def execute(self,inst,params):
        if getattr(self,'_transport_only',False):return OffcenterPush.execute(self,inst,params)
        if params.get('front',False):self.tool_push_front()
        else:self.tool_push_out()
        if self.under_table():return
        self.load(params.get('careful',False))
        if params.get('repair',False):self.repair_load()
        if all(self.cargo_ok(i) for i in range(2)):
            self.transport(params.get('c',0.),params.get('repair',False))
        if params.get('repair',False):self.repair_load()
        self.sk.set_gripper(False,steps=10)
        p=self.sk.eef_pos();self.sk.move_to([p[0],p[1],envs.TABLE_Z+.24])

    def default_params(self,inst):return dict(front=False,careful=False,repair=False,c=0.)
    def oracle_params(self,inst):return dict(front=True,careful=True,repair=True,c=inst['com_offset'] if inst['traps']['L5'] else 0.)
    def adapt_params(self,inst,history):
        # The L4 side hit is learned from actual prior outcome, not from inst['pane_side'].
        seen_geometry=any(h['outcome']['traps']['L4'] for h in history)
        seen_loading=any(h['outcome']['traps']['L2'] for h in history)
        pushes=[m for h in history for m in h['outcome']['box_moves']]
        return dict(front=seen_geometry,careful=seen_loading,repair=bool(history),c=self.bracket(pushes))

    def outcome(self,inst):
        # Check the motion budget before the evaluator settles the scene.
        budget_ok = self.sk.n_steps * .05 <= self.agent_max_steps * 3
        self.sk.hold(30)
        fit=self.sk.fit();cargo=[self.cargo_ok(i) for i in range(2)]
        ev=list(self.loadmon['events'])
        # Loading regressions count only while cart remains at the loading station.
        load_lost=[e for e in ev if e['event']=='lost' and e['cart_displacement']<.025 and e['cause']=='robot']
        loaded=self.loadmon['loaded']
        static=bool(np.max(np.abs(self.env.sim.data.qvel))<.05)
        robot=set(envs.robot_geom_ids(self.env)); items=set()
        for o in ('cube_1','blue_1',BOX,'stick_1'):items.update(envs.obj_geom_ids(self.env,o))
        touching=any((c.geom1 in robot and c.geom2 in items) or (c.geom2 in robot and c.geom1 in items)
                     for c in self.env.sim.data.contact[:self.env.sim.data.ncon])
        open_push = self.sk.pushed_open_since(self.loadmon['load_step'])
        success=bool(not open_push and not self.under_table() and all(cargo) and fit['inside'] and loaded
                     and not self.loadmon['departed_unloaded'] and static and not touching and budget_ok and self.sk.grip<0
                     and self._mon['stick_touched_cube'])
        moves=copy.deepcopy(self.sk.box_moves)
        return dict(success=success,stages=dict(retrieved=not self.under_table(),red=cargo[0],blue=cargo[1],parked=fit['inside'],loaded=loaded),
                    static=static,touching=bool(touching),tool_used=bool(self._mon['stick_touched_cube']),load_step=self.loadmon['load_step'],departure_step=self.loadmon['departure_step'],commands=self.sk.robot_commands,budget_ok=budget_ok,departed_unloaded=self.loadmon['departed_unloaded'],
                    events=ev,n_regressions=len(load_lost),n_restored=sum(e['event']=='restored' for e in ev),
                    traps=dict(L4=bool(self._mon['cube_hit_pane']),L2=bool(load_lost),L5=any(m['bad'] for m in moves)),
                    box_moves=moves,cart_pose=[*envs.obj_pos(self.env,BOX).tolist()],cart_fit=fit,
                    detail=('Platform pushed with open gripper. ' if open_push else '')+f'Retrieved={not self.under_table()}; cargo on marks={cargo}; platform parked={fit["inside"]}.')
