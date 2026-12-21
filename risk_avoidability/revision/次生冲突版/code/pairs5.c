#include "binding.c"
// Native log of first collision partner and short-range rectangle clearance.
// Only reads current entities from real or rolled-out environments.
static PyObject *edges(PyObject *self, PyObject *args) {
 VecEnv* v=unpack_vecenv(args); if(!v || !v->num_envs)return NULL;
 PyObject* a=PyList_New(0);
 for(int m=0;m<v->num_envs;m++){
  Drive* d=v->envs[m];int n=d->num_objects;
  for(int u=0;u<d->active_agent_count;u++){
   int i=d->active_agent_indices[u];
   Entity* e=d->entities+i;
   int h=e->collided_with_index;
   if(h>=0 && h<n && h!=i && d->logs[u].collision_rate>0){
    PyObject* z=Py_BuildValue("(iiid)",m,i,h,1.);
    PyList_Append(a,z);Py_DECREF(z);
   }
   if(e->removed || e->x<-9000 || e->length<=0) continue;
   for(int b1=0;b1<u;b1++){
    int j=d->active_agent_indices[b1];
    Entity* b=d->entities+j;
    float x=e->x-b->x,y=e->y-b->y;
    if(b->removed||b->x<-9000||b->length<=0||x*x+y*y>400.f||fabsf(e->z-b->z)>=3)continue;
    float c=cosf(e->heading),s=sinf(e->heading),C=cosf(b->heading),S=sinf(b->heading);
    float r=fabsf(c*C+s*S),t=fabsf(c*S-s*C);
    float g=fmaxf(fabsf(c*x+s*y)-.5f*(e->length+r*b->length+t*b->width),fabsf(s*x-c*y)-.5f*(e->width+t*b->length+r*b->width));
    g=fmaxf(g,fmaxf(fabsf(C*x+S*y)-.5f*(b->length+r*e->length+t*e->width),fabsf(S*x-C*y)-.5f*(b->width+t*e->length+r*e->width)));
    if(g<1.5f){
     PyObject* z=Py_BuildValue("(iiid)",m,i,j,.5*fminf(1.f,1.f-g/1.5f));
     PyList_Append(a,z);Py_DECREF(z);
    }
   }
  }
 }
 return a;
}
static PyMethodDef calls[]={{"edges",edges,METH_VARARGS,"pairwise safety margins"},{NULL,NULL,0,NULL}};
static struct PyModuleDef state={PyModuleDef_HEAD_INIT,"pairs5",NULL,-1,calls};
PyMODINIT_FUNC PyInit_pairs5(void){import_array();return PyModule_Create(&state);}
