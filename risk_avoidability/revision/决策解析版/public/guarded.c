// Clone-only safeguards for BehaviorBench. Real traffic is untouched.
#include "binding.c"
static PyObject *configure(PyObject*self, PyObject *args){
    PyObject *obj;
    int ego, count, horizon;
    if (!PyArg_ParseTuple(args,"Oiii",&obj,&ego,&count,&horizon)) return NULL;
    PyObject *t=PyTuple_Pack(1,obj);
    VecEnv *v=unpack_vecenv(t);
    Py_DECREF(t);
    if (!v || v->num_envs!=2*count) {PyErr_SetString(PyExc_ValueError,"invalid hypothesis count");return NULL;}
    int no_route=0;
    for(int k=0;k<v->num_envs;k++){
        Drive *d=v->envs[k];
        // The upstream route fallback can read stored expert tracks. Use
        // inertial continuation instead for agents without a matched lane.
        d->idm_min_gap=1.f; d->idm_headway_time=(k<count?1.5f:1.f);
        d->idm_accel_max=1.f; d->idm_decel_max=(k<count?3.f:2.f);
        for(int a=0;a<d->active_agent_count;a++){
            int i=d->active_agent_indices[a];
            Entity *e=&d->entities[i];
            // PPO worlds do not initialize IDM routes. Build them from
            // observable pose and the static lanes for either background.
            if (i!=ego && !e->removed && e->x!=-10000.f && k==0) build_route_for_agent(d,i);
            if (i!=ego && k>0) {
                Drive *ref=v->envs[0];
                Entity *r=ref->entities+i;
                if (r->route_size!=e->route_size || (r->route_size>0 && !e->route_x)) {
                    free(e->route_x); free(e->route_y); free(e->route_heading);
                    e->route_x=e->route_y=e->route_heading=NULL;
                    e->route_size=r->route_size;
                    if(r->route_size){
                        size_t bytes=sizeof(float)*r->route_size;
                        e->route_x=malloc(bytes);e->route_y=malloc(bytes);e->route_heading=malloc(bytes);
                    }
                }
                if (r->route_size>0) {
                    size_t bytes=sizeof(float)*r->route_size;
                    memcpy(e->route_x,r->route_x,bytes);memcpy(e->route_y,r->route_y,bytes);
                    memcpy(e->route_heading,r->route_heading,bytes);
                }
                e->route_progress=0;
            }
            if (i!=ego && e->route_size<2) no_route++;
            e->movement_mode=(i==ego || e->route_size<2)?MOVEMENT_DYNAMICS:MOVEMENT_IDM;
            e->idm_target_velocity=15.f; e->idm_lateral_offset=0.f;
            // Clear partner index after restoring from an upstream snapshot
            // (the snapshot does not include collision partner fields).
            e->collided_with_index=-1;
        }
        // Remove expert stepping in the cloned worlds only. Keep the
        // complete actor list for collision detection.
        d->expert_static_agent_count=0;
        d->idm_others=0;
    }
    return PyLong_FromLong(no_route/(2*count));
}
static PyObject *recover_velocity(PyObject*self, PyObject *args) {
    PyObject *obj,*vel;
    if(!PyArg_ParseTuple(args,"OO",&obj,&vel))return NULL;
    PyObject *t=PyTuple_Pack(1,obj);
    VecEnv *v=unpack_vecenv(t); Py_DECREF(t);
    if (!v || !v->num_envs) return NULL;
    if(!PyArray_Check(vel) || PyArray_TYPE((PyArrayObject*)vel)!=NPY_DOUBLE ||
       PyArray_NDIM((PyArrayObject*)vel)!=2 ||
       PyArray_DIM((PyArrayObject*)vel,0)!=((Drive*)v->envs[0])->num_objects ||
       PyArray_DIM((PyArrayObject*)vel,1)!=2){PyErr_SetString(PyExc_ValueError,"invalid velocity shape");return NULL;}
    for(int k=0;k<v->num_envs;k++){
        Drive *d=v->envs[k];
        for(int n=0;n<d->static_agent_count;n++){
            int id=d->static_agent_indices[n];
            Entity *e=d->entities+id;
            if(e->type!=PEDESTRIAN && e->type!=CYCLIST) continue;
            e->vx=*(double*)PyArray_GETPTR2((PyArrayObject*)vel,id,0);
            e->vy=*(double*)PyArray_GETPTR2((PyArrayObject*)vel,id,1);
        }
    }
    Py_RETURN_NONE;
}
static PyObject *advance(PyObject*self, PyObject*args){
    VecEnv *v=unpack_vecenv(args); if (!v || !v->num_envs)return NULL;
    for(int k=0;k<v->num_envs;k++){
        Drive *d=v->envs[k];
        for(int n=0;n<d->static_agent_count;n++){
            Entity *e=d->entities+d->static_agent_indices[n];
            if ((e->type!=PEDESTRIAN && e->type!=CYCLIST) || e->x==INVALID_POSITION) continue;
            e->x+=e->vx*d->dt; e->y+=e->vy*d->dt;
        }
    }
    Py_RETURN_NONE;
}
static PyMethodDef guarded_methods[]={{"recover_velocity",recover_velocity,METH_VARARGS,"clone-only motion estimates"},{"configure",configure,METH_VARARGS,"clone-local traffic hypotheses"},{"advance",advance,METH_VARARGS,"advance vulnerable road users at observed velocity"},{NULL,NULL,0,NULL}};
static struct PyModuleDef mod={PyModuleDef_HEAD_INIT,"guarded",NULL,-1,guarded_methods};
PyMODINIT_FUNC PyInit_guarded(void){import_array();return PyModule_Create(&mod);}
