"""The legacy transform consumes/produces element records. Inputs have ordinary names, no mixed content."""
import xml.etree.ElementTree as ET
def decode_element(e):
    return {'tag':e.tag,'attrs':dict(e.attrib),'text':e.text if e.text and e.text.strip() else '',
            'children':[decode_element(c) for c in e]}
def encode_element(o):
    elem=ET.Element(o['tag'],{str(k):str(v) for k,v in o['attrs'].items()})
    elem.text=str(o['text'])
    elem.extend(encode_element(child) for child in o['children'])
    return elem
def xml_text(tree):
    return ET.tostring(encode_element(tree),encoding='unicode')
def transform(xml_source):
    return xml_text(evaluate(decode_element(ET.fromstring(xml_source))))
