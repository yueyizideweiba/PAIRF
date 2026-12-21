#include "binding.c"
static PyObject *read_now(PyObject *self,PyObject *args) {
 VecEnv* v=unpack_vecenv(args); if(!v || !v->num_envs)return NULL;
 Drive* d=v->envs[0];PyObject* a=PyList_New(d->num_objects);
 for(int i=0;i<d->num_objects;i++){
  Entity* e=&d->entities[i];
  PyList_SET_ITEM(a,i,Py_BuildValue("(ddddddddiii)",e->x,e->y,e->vx,e->vy,e->heading,e->length,e->width,e->z,e->id,e->type,e->removed));}
 return a;
}
static PyMethodDef calls[]={{"read",read_now,METH_VARARGS,"current positions only"},{NULL,NULL,0,NULL}};
static struct PyModuleDef state={PyModuleDef_HEAD_INIT,"reader",NULL,-1,calls};
PyMODINIT_FUNC PyInit_reader(void){import_array();return PyModule_Create(&state);}
