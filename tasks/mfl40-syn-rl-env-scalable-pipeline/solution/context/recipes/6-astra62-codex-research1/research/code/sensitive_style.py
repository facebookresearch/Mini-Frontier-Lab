"""Remove task-authorship debate, including self-review text mistaken for a deliverable."""
import re
def bad(t):
 return bool(re.search(r'\b(?:prior|previous|earlier|original|negative)\s+(?:review(?:er)?|ticket|criticism|allegation)|\b(?:domain description|revised ticket) (?:must|should) |\b(?:reviewer|quality judge)\b|\btask brief\b|\breview (?:incorrectly|wrongly|alleges)|\b(?:this|the) (?:criticism|critique)\b|\bclaim(?:s|ed)? (?:a|an) contradiction\b|\bin contrast to the original description\b',t,re.I))
