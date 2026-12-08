"""Temporary-script TSFC accounting and isolation from shared sizing code."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import p650_dash_table as study
from enginesim import FlightCondition, evaluate_turbojet, p650_like


@pytest.mark.parametrize('h,mach', [(0,0),(17000,1.05),(36000,.5),(50000,1.5)])
def test_grid_matches_original_cycle(h,mach):
    direct=evaluate_turbojet(p650_like(),FlightCondition(h,mach))
    assert study.load_tsfc_grid().lookup(h,mach) == pytest.approx(direct.specific_fuel_consumption_lbm_lbf_h,rel=1e-12)


def test_midpoint_interpolation():
    grid=study.load_tsfc_grid()
    corners=[grid.lookup(h,m) for h in [17000,17500] for m in [1,1.025]]
    assert grid.lookup(17250,1.0125) == pytest.approx(sum(corners)/4)


@pytest.mark.parametrize('h,mach',[(-1,0),(50001,1),(0,-.01),(0,1.51),(float('nan'),1)])
def test_refuses_extrapolation(h,mach):
    with pytest.raises(ValueError,match='extrapolation'):
        study.load_tsfc_grid().lookup(h,mach)


def test_local_dash_approximation_and_installation():
    fuel=study.StudyFuel()
    m=replace(study.inputs.mission_case(),M=1.05,t_super=8,eta_inst=.97)
    assert fuel.dash_fuel(m,17000,80,146.1,1.363) == pytest.approx(study.load_tsfc_grid().lookup(17000,1.05)*80/.97*8/3600)
    legacy=study.StudyFuel('catalogue')
    assert legacy.dash_fuel(m,17000,80,146.1,1.363) == pytest.approx(1.363*80/.97*8/3600)


def test_path_fuel_pairs_local_thrust_and_tsfc():
    fuel=study.StudyFuel()
    m=SimpleNamespace(accel_margin=0,eta_inst=1)
    points=[SimpleNamespace(altitude=17000,mach=1.05,lapse=.75),
            SimpleNamespace(altitude=20000,mach=.8,lapse=.6)]
    segment=SimpleNamespace(points=points,time_coefficient=0,minimum_time=10)
    loads=[(segment,1,.6,.75)]
    expected=10*max(study.load_tsfc_grid().lookup(p.altitude,p.mach)*146.1*p.lapse/3600 for p in points)
    assert fuel.path_fuel(m,loads,50,146.1,1.363) == pytest.approx((expected,10))
    m.eta_inst=.8
    assert fuel.path_fuel(m,loads,50,146.1,1.363)[0] == pytest.approx(expected)


def test_hooks_restore_after_exception():
    modules=[study.mission_path,study.mission_sim,study.missionsweep]
    original=[m.thrust_lapse for m in modules]
    check=study.mission_sim.path_fuel
    fit=json.loads((HERE/'plots/p650/lapse_fit.json').read_text())
    with pytest.raises(RuntimeError,match='sentinel'):
        with study.p650_lapse(fit,study.StudyFuel()):
            assert study.mission_sim.path_fuel != check
            raise RuntimeError('sentinel')
    assert [m.thrust_lapse for m in modules] == original
    assert study.mission_sim.path_fuel is check


@pytest.mark.parametrize('mode,policy',[('catalogue','required_thrust'),('p650_grid','required_thrust'),('p650_grid','full_throttle')])
def test_disposable_model_and_independent_fuel_checks(mode,policy):
    before={p:p.read_bytes() for p in study.CORE.glob('*.py')}
    m=replace(study.inputs.mission_case(),W_max=100,accel_margin=.15)
    # Temporary options must not leak into the shared configuration schema.
    assert 'fuel_model' not in asdict(m)
    assert 'dash_fuel_model' not in asdict(m)
    fuel=study.StudyFuel(mode,policy)
    fit=json.loads((HERE/'plots/p650/lapse_fit.json').read_text())
    with study.p650_lapse(fit,fuel):
        state=study.solve_case(17000,m,None,'ipopt',fuel)
        segments=study.mission_path.flight_segments(m,17000)
        loads=study.mission_path.segment_loads(m,segments,weight=state['W_TO'],S=state['S'],tau=state['tau'],
                   c_sw=state['c_sw'],L=state['L_fus'],d=state['d_fus'])
        total=0
        for segment,drag,low,_ in loads:
            time=max(segment.minimum_time,state['W_TO']*segment.time_coefficient/(state['T_SL']*low*m.eta_inst-drag))
            tsfc=lambda p: study.load_tsfc_grid().lookup(p.altitude,p.mach) if mode=='p650_grid' else state['c_T']
            total+=time*max(tsfc(p)*state['T_SL']*p.lapse/3600 for p in segment.points)
        assert state['W_f_climb']-m.f_TO*state['W_TO'] == pytest.approx(total,abs=1e-4)
        assert state['W_f_cruis'] == pytest.approx(fuel.dash_fuel(m,17000,state['T_seg'],state['T_SL'],state['c_T']),abs=1e-4)
    assert all(p.read_bytes()==original for p,original in before.items())
    assert len(state['replaced_fuel_constraints'])==2
    assert state['constraint_residual']<1e-5
    if policy=='required_thrust':
        expected=48.8795 if mode=='catalogue' else 50.2134
        assert state['W_TO']==pytest.approx(expected,abs=.002)


def test_normal_sizing_still_uses_original_catalogue_fuel():
    m=study.inputs.mission_case()
    _,_,state=study.mission_sim.solve_mission(study.mission_sim.build_mission(17000,m))
    assert state['c_T']==pytest.approx(1.363)
    assert state['W_TO']==pytest.approx(50.3062,abs=.002)
    assert 'fuel_model' not in asdict(m)
