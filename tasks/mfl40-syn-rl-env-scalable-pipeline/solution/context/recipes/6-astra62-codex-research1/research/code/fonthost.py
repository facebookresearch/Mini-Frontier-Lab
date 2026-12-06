"""Compile OpenType feature source into a fresh test face and invoke the declared HarfBuzz host (units = font units)."""
from io import BytesIO
from pathlib import Path
import ctypes as C,ctypes.util,json,sys
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
import model
P=C.c_void_p;U=C.c_uint;I=C.c_int
hb=C.CDLL('libharfbuzz.so.0')
def fn(n,t,*a):
 f=getattr(hb,'hb_'+n);f.restype=t;f.argtypes=list(a);return f
blob=fn('blob_create',P,C.c_char_p,U,I,P,P);face=fn('face_create',P,P,U);font=fn('font_create',P,P);ot=fn('ot_font_set_funcs',None,P)
scale=fn('font_set_scale',None,P,I,I);buf=fn('buffer_create',P);add=fn('buffer_add_utf32',None,P,C.POINTER(U),I,U,I);direction=fn('buffer_set_direction',None,P,I);script=fn('buffer_set_script',None,P,U);lang=fn('buffer_set_language',None,P,P);ln=fn('language_from_string',P,C.c_char_p,I);cl=fn('buffer_set_cluster_level',None,P,I)
class Info(C.Structure):_fields_=[('id',U),('mask',U),('cluster',U),('v1',U),('v2',U)]
class Pos(C.Structure):_fields_=[('xa',I),('ya',I),('xo',I),('yo',I),('v',U)]
class Feat(C.Structure):_fields_=[('tag',U),('value',U),('start',U),('end',U)]
shape=fn('shape',None,P,P,C.POINTER(Feat),U);infos=fn('buffer_get_glyph_infos',C.POINTER(Info),P,C.POINTER(U));positions=fn('buffer_get_glyph_positions',C.POINTER(Pos),P,C.POINTER(U))
def tag(s):return int.from_bytes(s.encode('ascii'),'big')
def make(path):
 glyphs=['.notdef']+list(model.WIDTHS);f=FontBuilder(1000,isTTF=True);f.setupGlyphOrder(glyphs);f.setupCharacterMap({0xe000+i:g for i,g in enumerate(glyphs[1:])});f.setupGlyf({g:TTGlyphPen(None).glyph() for g in glyphs});f.setupHorizontalMetrics({g:(model.WIDTHS.get(g,500),0) for g in glyphs});f.setupHorizontalHeader(ascent=850,descent=-150);f.setupNameTable(dict(familyName='Diagnostic',styleName='Regular'));f.setupOS2(sTypoAscender=850,sTypoDescender=-150,usWinAscent=850,usWinDescent=150);f.setupPost();f.setupMaxp();addOpenTypeFeaturesFromString(f.font,Path(path).read_text(),filename=str(Path(path).resolve()));stream=BytesIO();f.font.save(stream);data=stream.getvalue();b=blob(data,len(data),0,None,None);fa=face(b,0);fo=font(fa);ot(fo);scale(fo,1000,1000);fn('face_destroy',None,P)(fa);fn('blob_destroy',None,P)(b);return fo,glyphs
def render(compiled,j):
 fo,glyphs=compiled;u=buf()
 try:
  ids=[0xe000+glyphs.index(g)-1 for g in j['glyphs']];add(u,(U*len(ids))(*ids),len(ids),0,len(ids));direction(u,4);script(u,tag('Latn'));lang(u,ln(b'en',2));cl(u,1)
  feats=(Feat*len(model.TAGS))(*(Feat(tag(t),int(t in j['enabled']),0,0xffffffff) for t in model.TAGS));shape(fo,u,feats,len(feats));k=U();i=infos(u,C.byref(k));p=positions(u,C.byref(k))
  return [[glyphs[i[z].id],p[z].xa,p[z].ya,p[z].xo,p[z].yo] for z in range(k.value)]
 finally:fn('buffer_destroy',None,P)(u)
if __name__=='__main__':
 print(json.dumps(render(make(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text()))))
