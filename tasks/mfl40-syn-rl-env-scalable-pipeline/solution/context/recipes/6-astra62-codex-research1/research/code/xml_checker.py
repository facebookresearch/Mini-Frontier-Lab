"""Run the stylesheet with libxslt and compare parsed XML trees."""
from pathlib import Path
from lxml import etree
def parser():return etree.XMLParser(resolve_entities=False,load_dtd=False,no_network=True,remove_comments=True,remove_pis=True)
def xml(text):return etree.fromstring(text.encode('utf-8'),parser=parser())
def content(s):return s if s and s.strip() else ''
def tree(element):
    return [element.tag,sorted(element.attrib.items()),content(element.text),
            [[tree(ch),content(ch.tail)] for ch in element]]
def load_impl(path):
    return etree.XSLT(xml(Path(path).read_text()),access_control=etree.XSLTAccessControl.DENY_ALL)
def product(impl,d):
    res=impl(xml(d))
    # Compare the document resulting from serialization as deployed.
    root=etree.fromstring(bytes(res),parser=parser())
    return tree(root)
def comparison(impl,d,m):
    reference=m.transform(d)
    got=product(impl,d)
    return got,tree(xml(reference)),reference
