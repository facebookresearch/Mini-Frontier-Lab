/* CPython fast path for the existing vLLM sha256/pickle-5 text block keys.
 * Plain integer IDs only. Salting, multimodal inputs and other hash functions
 * stay in vLLM. Return None on an unsupported value; never reuse a partial key.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>
#include <stdint.h>
extern unsigned char *SHA256(const unsigned char *, size_t, unsigned char *);

/* An integer in the signed 32-bit domain is exactly BININT1, BININT2 or BININT
 * in CPython's protocol 5. Booleans, int subclasses and larger ints fall back. */
static int add_id(unsigned char **dst, PyObject *v) {
    if (!PyLong_CheckExact(v)) return 0;
    int overflow=0;
    long t=PyLong_AsLongAndOverflow(v,&overflow);
    if (overflow || t<INT32_MIN || t>INT32_MAX) return 0;
    unsigned char *p=*dst;
    uint32_t x=(uint32_t)t;
    if (x<256) { *p++='K'; *p++=(unsigned char)x; }
    else if (x<65536) { *p++='M'; *p++=(unsigned char)x; *p++=(unsigned char)(x>>8); }
    else { *p++='J'; for (int j=0;j<4;++j) *p++=(unsigned char)(x>>(8*j)); }
    *dst=p;return 1;
}
static unsigned char *close_tuple(unsigned char *p, int n) {
    *p++=n==0 ? ')' : n<=3 ? (unsigned char)(0x84+n) : 't';
    if (n) *p++=0x94;
    return p;
}
static PyObject *chain(PyObject *self,PyObject *args) {
    PyObject *ids,*prev;
    Py_ssize_t start,end;
    int width,ahead;
    if (!PyArg_ParseTuple(args,"OOnnii",&ids,&prev,&start,&end,&width,&ahead)) return NULL;
    if (!PyList_CheckExact(ids)||!PyBytes_CheckExact(prev)||PyBytes_GET_SIZE(prev)!=32||
        start<0||end<start||width<1||width>1024||ahead<0||ahead>16||
        end>PyList_GET_SIZE(ids)-ahead||(end-start)%width) Py_RETURN_NONE;
    const Py_ssize_t nb=(end-start)/width;
    PyObject *out=PyList_New(nb);
    if (!out) return NULL;
    /* Upper bound: five bytes per accepted integer plus framing and opcodes;
       small fixed buffer never crosses CPython's 64 KiB frame boundary. */
    unsigned char msg[5*(1024+16)+96],hist[32];
    memcpy(hist,PyBytes_AS_STRING(prev),32);
    for (Py_ssize_t i=0;i<nb;++i,start+=width) {
        msg[0]=0x80;msg[1]=5;msg[2]=0x95;
        unsigned char *p=msg+11;
        *p++='C';*p++=32;memcpy(p,hist,32);p+=32;*p++=0x94;
        if (width>3) *p++='(';
        for (int j=0;j<width;++j)
            if (!add_id(&p,PyList_GET_ITEM(ids,start+j))) goto unsupported;
        p=close_tuple(p,width);
        if (ahead) {
            if (ahead+1>3) *p++='(';
            *p++='N'; /* tuple(None, *lookahead) */
            for (int j=0;j<ahead;++j)
                if (!add_id(&p,PyList_GET_ITEM(ids,start+width+j))) goto unsupported;
            p=close_tuple(p,ahead+1);
        } else *p++='N';
        *p++=0x87;*p++=0x94;*p++='.';
        uint64_t frame=(uint64_t)(p-(msg+11));
        for (int j=0;j<8;++j) msg[3+j]=(unsigned char)(frame>>(j*8));
        if (!SHA256(msg,(size_t)(p-msg),hist)) goto unsupported;
        PyObject *key=PyBytes_FromStringAndSize((char *)hist,32);
        if (!key) { Py_DECREF(out);return NULL; }
        PyList_SET_ITEM(out,i,key);
    }
    return out;
unsupported:
    Py_DECREF(out);
    Py_RETURN_NONE;
}
static PyMethodDef funcs[]={{"chain",chain,METH_VARARGS,"Equivalent SHA-256 chain for validated plain text blocks."},{NULL,NULL,0,NULL}};
static struct PyModuleDef mod={PyModuleDef_HEAD_INIT,"_hopper_hash",NULL,-1,funcs};
PyMODINIT_FUNC PyInit__hopper_hash(void) { return PyModule_Create(&mod); }
