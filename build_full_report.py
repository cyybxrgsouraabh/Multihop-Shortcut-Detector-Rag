import zipfile
import xml.etree.ElementTree as ET
import os

docx_in = '/Users/adm1/.gemini/antigravity/brain/58ecb90a-92e4-4fe0-b343-676c12cc46e8/.user_uploaded/media_1794933978361_27970c2e.docx'
docx_out = '/Users/adm1/Desktop/coding/Multihop-Shortcuts/HIPER_Rag_Report.docx'

# Namespace setup
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
M = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
V = 'urn:schemas-microsoft-com:vml'
WP = 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'
W10 = 'urn:schemas-microsoft-com:office:word'
W14 = 'http://schemas.microsoft.com/office/word/2010/wordml'
W15 = 'http://schemas.microsoft.com/office/word/2012/wordml'
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
PIC = 'http://schemas.openxmlformats.org/drawingml/2006/picture'
XML_NS = 'http://www.w3.org/XML/1998/namespace'
ET.register_namespace('xml', XML_NS)


for prefix, uri in [
    ('w', W), ('r', R), ('m', M), ('v', V), ('wp', WP),
    ('w10', W10), ('w14', W14), ('w15', W15), ('a', A), ('pic', PIC)
]:
    ET.register_namespace(prefix, uri)

def qn(tag):
    return f'{{{W}}}{tag}'

def make_el(tag, attrib=None, **extra):
    el = ET.Element(qn(tag), attrib=attrib or {}, **extra)
    return el

def sub_el(parent, tag, attrib=None, **extra):
    el = ET.SubElement(parent, qn(tag), attrib=attrib or {}, **extra)
    return el

def make_toc_item(title, anchor, page_str, level=1, is_first=False):
    p = make_el('p')
    pPr = sub_el(p, 'pPr')
    sub_el(pPr, 'pStyle', {qn('val'): f'TOC{level}'})
    rPr = sub_el(pPr, 'rPr')
    sub_el(rPr, 'rFonts', {qn('asciiTheme'): 'minorHAnsi', qn('eastAsiaTheme'): 'minorEastAsia', qn('hAnsiTheme'): 'minorHAnsi', qn('cstheme'): 'minorBidi'})
    if level == 1:
        sub_el(rPr, 'b', {qn('val'): '0'})
        sub_el(rPr, 'bCs', {qn('val'): '0'})
    else:
        sub_el(rPr, 'sz', {qn('val'): '22'})
        sub_el(rPr, 'szCs', {qn('val'): '22'})
    sub_el(rPr, 'noProof')

    if is_first:
        r_fld_begin = sub_el(p, 'r')
        sub_el(r_fld_begin, 'fldChar', {qn('fldCharType'): 'begin'})
        r_instr = sub_el(p, 'r')
        sub_el(r_instr, 'instrText').text = 'TOC \\h \\o "1-2"'
        r_fld_sep = sub_el(p, 'r')
        sub_el(r_fld_sep, 'fldChar', {qn('fldCharType'): 'separate'})

    hyperlink = sub_el(p, 'hyperlink', {qn('anchor'): anchor, qn('history'): '1'})
    
    r_text = sub_el(hyperlink, 'r')
    r_text_rPr = sub_el(r_text, 'rPr')
    sub_el(r_text_rPr, 'rStyle', {qn('val'): 'Hyperlink'})
    sub_el(r_text_rPr, 'noProof')
    sub_el(r_text, 't').text = title

    r_tab = sub_el(hyperlink, 'r')
    sub_el(sub_el(r_tab, 'rPr'), 'noProof')
    sub_el(r_tab, 'tab')

    r_fld1 = sub_el(hyperlink, 'r')
    sub_el(sub_el(r_fld1, 'rPr'), 'noProof')
    sub_el(r_fld1, 'fldChar', {qn('fldCharType'): 'begin'})

    r_fld2 = sub_el(hyperlink, 'r')
    sub_el(sub_el(r_fld2, 'rPr'), 'noProof')
    instr = sub_el(r_fld2, 'instrText', {'{http://www.w3.org/XML/1998/namespace}space': 'preserve'})
    instr.text = f' PAGEREF {anchor} \\h '

    r_fld3 = sub_el(hyperlink, 'r')
    sub_el(sub_el(r_fld3, 'rPr'), 'noProof')
    sub_el(r_fld3, 'fldChar', {qn('fldCharType'): 'separate'})

    r_fld4 = sub_el(hyperlink, 'r')
    sub_el(sub_el(r_fld4, 'rPr'), 'noProof')
    sub_el(r_fld4, 't').text = str(page_str)

    r_fld5 = sub_el(hyperlink, 'r')
    sub_el(sub_el(r_fld5, 'rPr'), 'noProof')
    sub_el(r_fld5, 'fldChar', {qn('fldCharType'): 'end'})

    return p

def make_front_heading(title, bookmark_id, bookmark_name):
    p = make_el('p')
    pPr = sub_el(p, 'pPr')
    sub_el(pPr, 'pStyle', {qn('val'): 'FrontHeading'})
    sub_el(pPr, 'pageBreakBefore')
    sub_el(pPr, 'spacing', {qn('before'): '240', qn('after'): '240'})

    sub_el(p, 'bookmarkStart', {qn('id'): str(bookmark_id), qn('name'): bookmark_name})
    r = sub_el(p, 'r')
    sub_el(r, 't').text = title
    sub_el(p, 'bookmarkEnd', {qn('id'): str(bookmark_id)})
    return p

def make_para(text_runs, style='BodyText', align='left', space_after='160', line_spacing='288'):
    # text_runs is list of tuples: (text, is_bold, is_italic)
    p = make_el('p')
    pPr = sub_el(p, 'pPr')
    if style:
        sub_el(pPr, 'pStyle', {qn('val'): style})
    if align != 'left':
        sub_el(pPr, 'jc', {qn('val'): align})
    if space_after:
        sub_el(pPr, 'spacing', {qn('after'): str(space_after), qn('line'): str(line_spacing), qn('lineRule'): 'auto'})
    
    for item in text_runs:
        if isinstance(item, str):
            text = item
            bold = False
            italic = False
        else:
            text = item[0]
            bold = item[1] if len(item) > 1 else False
            italic = item[2] if len(item) > 2 else False
        
        r = sub_el(p, 'r')
        rPr = sub_el(r, 'rPr')
        sub_el(rPr, 'rFonts', {qn('ascii'): 'Arial', qn('hAnsi'): 'Arial', qn('cs'): 'Arial'})
        sub_el(rPr, 'sz', {qn('val'): '22'})
        sub_el(rPr, 'szCs', {qn('val'): '22'})
        if bold:
            sub_el(rPr, 'b')
            sub_el(rPr, 'bCs')
        if italic:
            sub_el(rPr, 'i')
            sub_el(rPr, 'iCs')
        
        t = sub_el(r, 't')
        if text.startswith(' ') or text.endswith(' '):
            t.set(f'{{{XML_NS}}}space', 'preserve')
        t.text = text
    return p

def make_list_table(headers, rows, col_widths):
    # headers: list of strings
    # rows: list of tuples/lists of strings
    # col_widths: list of ints (dxa)
    tbl = make_el('tbl')
    
    # tblPr
    tblPr = sub_el(tbl, 'tblPr')
    sub_el(tblPr, 'tblW', {qn('w'): str(sum(col_widths)), qn('type'): 'dxa'})
    sub_el(tblPr, 'jc', {qn('val'): 'center'})
    borders = sub_el(tblPr, 'tblBorders')
    for b_name in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']:
        sub_el(borders, b_name, {qn('val'): 'single', qn('sz'): '4', qn('space'): '0', qn('color'): 'D3D3D3'})
    
    cell_mar = sub_el(tblPr, 'tblCellMar')
    sub_el(cell_mar, 'top', {qn('w'): '120', qn('type'): 'dxa'})
    sub_el(cell_mar, 'bottom', {qn('w'): '120', qn('type'): 'dxa'})
    sub_el(cell_mar, 'left', {qn('w'): '160', qn('type'): 'dxa'})
    sub_el(cell_mar, 'right', {qn('w'): '160', qn('type'): 'dxa'})
    
    # tblGrid
    tblGrid = sub_el(tbl, 'tblGrid')
    for w in col_widths:
        sub_el(tblGrid, 'gridCol', {qn('w'): str(w)})
        
    # Header row
    tr = sub_el(tbl, 'tr')
    trPr = sub_el(tr, 'trPr')
    sub_el(trPr, 'tblHeader')
    sub_el(trPr, 'cantSplit')
    for i, h in enumerate(headers):
        tc = sub_el(tr, 'tc')
        tcPr = sub_el(tc, 'tcPr')
        sub_el(tcPr, 'tcW', {qn('w'): str(col_widths[i]), qn('type'): 'dxa'})
        sub_el(tcPr, 'shd', {qn('val'): 'clear', qn('color'): 'auto', qn('fill'): '2E75B6'})
        sub_el(tcPr, 'vAlign', {qn('val'): 'center'})
        
        align = 'center' if i != 1 else 'left'
        p = sub_el(tc, 'p')
        pPr = sub_el(p, 'pPr')
        sub_el(pPr, 'jc', {qn('val'): align})
        sub_el(pPr, 'spacing', {qn('before'): '80', qn('after'): '80'})
        r = sub_el(p, 'r')
        rPr = sub_el(r, 'rPr')
        sub_el(rPr, 'rFonts', {qn('ascii'): 'Arial', qn('hAnsi'): 'Arial'})
        sub_el(rPr, 'b')
        sub_el(rPr, 'color', {qn('val'): 'FFFFFF'})
        sub_el(rPr, 'sz', {qn('val'): '21'})
        sub_el(r, 't').text = h

    # Data rows
    for r_idx, row in enumerate(rows):
        tr = sub_el(tbl, 'tr')
        trPr = sub_el(tr, 'trPr')
        sub_el(trPr, 'cantSplit')
        bg_fill = 'F2F4F7' if r_idx % 2 == 1 else 'FFFFFF'
        for i, val in enumerate(row):
            tc = sub_el(tr, 'tc')
            tcPr = sub_el(tc, 'tcPr')
            sub_el(tcPr, 'tcW', {qn('w'): str(col_widths[i]), qn('type'): 'dxa'})
            if bg_fill != 'FFFFFF':
                sub_el(tcPr, 'shd', {qn('val'): 'clear', qn('color'): 'auto', qn('fill'): bg_fill})
            sub_el(tcPr, 'vAlign', {qn('val'): 'center'})
            
            align = 'center' if i != 1 else 'left'
            p = sub_el(tc, 'p')
            pPr = sub_el(p, 'pPr')
            sub_el(pPr, 'jc', {qn('val'): align})
            sub_el(pPr, 'spacing', {qn('before'): '60', qn('after'): '60'})
            r = sub_el(p, 'r')
            rPr = sub_el(r, 'rPr')
            sub_el(rPr, 'rFonts', {qn('ascii'): 'Arial', qn('hAnsi'): 'Arial'})
            sub_el(rPr, 'sz', {qn('val'): '20'})
            if i == 0:
                sub_el(rPr, 'b')
            sub_el(r, 't').text = str(val)

    return tbl

with zipfile.ZipFile(docx_in, 'r') as z:
    doc_xml = z.read('word/document.xml')

root = ET.fromstring(doc_xml)
namespaces = {'w': W}
body = root.find('w:body', namespaces)

# 1. Update Table of Contents
sdt = body[23]
sdtContent = sdt.find('w:sdtContent', namespaces)

# Collect all new TOC items
new_toc_data = [
    ("Declaration by Student", "_Toc_Declaration", "3", 1),
    ("Acknowledgement", "_Toc_Acknowledgement", "4", 1),
    ("List of Figures", "_Toc_Figures", "5", 1),
    ("List of Tables", "_Toc_Tables", "6", 1),
    ("1. Introduction", "_Toc245814509", "7", 1),
    ("1.1 Background", "_Toc245814510", "7", 2),
    ("1.2 Overview of HIPER", "_Toc245814511", "7", 2),
    ("2. Problem Statement", "_Toc245814512", "7", 1),
    ("2.1 A Complex Question Can Sometimes Be Answered in One Step", "_Toc245814513", "7", 2),
    ("2.2 The Vector-Index Shortcut", "_Toc245814514", "8", 2),
    ("2.3 Formal Formulation", "_Toc245814515", "8", 2),
    ("3. Objectives", "_Toc245814516", "8", 1),
    ("4. Literature Review", "_Toc245814517", "9", 1),
    ("4.1 Gap Analysis", "_Toc245814518", "9", 2),
    ("4.2 Literature Review Matrix", "_Toc245814519", "9", 2),
    ("5. Proposed Solution: HIPER", "_Toc245814520", "10", 1),
    ("6. Methodology", "_Toc245814521", "11", 1),
    ("6.1 Decision Pipeline", "_Toc245814522", "11", 2),
    ("6.2 Index-Aware Tabular Features", "_Toc245814523", "11", 2),
    ("6.3 Neural Signals with LoRA", "_Toc245814524", "12", 2),
    ("6.4 Feature Fusion and Ensemble", "_Toc245814525", "12", 2),
    ("6.5 Decision Threshold", "_Toc245814526", "12", 2),
    ("7. Dataset Curation", "_Toc245814527", "13", 1),
    ("7.1 Source Datasets", "_Toc245814528", "13", 2),
    ("7.2 Labelling Strategy", "_Toc245814529", "13", 2),
    ("7.3 Final Dataset and Splits", "_Toc245814530", "14", 2),
    ("References", "_Toc245814531", "14", 1),
]

# Clear old TOC entries inside sdtContent
sdtContent.clear()

for i, (title, anchor, page, lvl) in enumerate(new_toc_data):
    is_first = (i == 0)
    item_p = make_toc_item(title, anchor, page, level=lvl, is_first=is_first)
    sdtContent.append(item_p)

# Append closing field paragraph for TOC
closing_p = make_el('p')
closing_pPr = sub_el(closing_p, 'pPr')
sub_el(closing_pPr, 'pStyle', {qn('val'): 'TOC1'})
closing_r = sub_el(closing_p, 'r')
sub_el(closing_r, 'fldChar', {qn('fldCharType'): 'end'})
sdtContent.append(closing_p)

# 2. Build the 4 new sections elements
section_elements = []

# --- DECLARATION BY STUDENT ---
section_elements.append(make_front_heading("Declaration by Student", 100, "_Toc_Declaration"))

decl_p1 = [
    ("I, ", False),
    ("Sourabh Singh Bisht", True),
    (", student of ", False),
    ("B.Sc. (Hons.) Computer Science, Semester VII", True),
    (", Roll No. ", False),
    ("4019", True),
    (", Ram Lal Anand College, University of Delhi, hereby declare that the project report entitled ", False),
    ("“HIPER-Rag: Adaptive Index Aware Multi-Hop Query Router for RAG”", True),
    (" submitted to the Department of Computer Science, Ram Lal Anand College, University of Delhi, is an authentic record of original and independent work carried out by me under the supervision and guidance of ", False),
    ("Ms. Manisha Wadhwa", True),
    (", Assistant Professor, Department of Computer Science.", False)
]
section_elements.append(make_para(decl_p1, style='Normal', space_after='180'))

decl_p2 = [
    ("I further declare that the content of this project report, either in full or in part, has not been submitted previously to this or any other institution or university for the award of any degree, diploma, or certificate.", False)
]
section_elements.append(make_para(decl_p2, style='Normal', space_after='480'))

# Signature Block
section_elements.append(make_para([("Date:  ____________________", False)], style='Normal', space_after='80'))
section_elements.append(make_para([("Place: New Delhi", False)], style='Normal', space_after='400'))

section_elements.append(make_para([("Sourabh Singh Bisht", True)], style='Normal', space_after='40'))
section_elements.append(make_para([("Roll No.: 4019", False)], style='Normal', space_after='40'))
section_elements.append(make_para([("B.Sc. (Hons.) Computer Science, Semester VII", False)], style='Normal', space_after='40'))
section_elements.append(make_para([("Ram Lal Anand College, University of Delhi", False)], style='Normal', space_after='200'))


# --- ACKNOWLEDGEMENT ---
section_elements.append(make_front_heading("Acknowledgement", 101, "_Toc_Acknowledgement"))

ack_p1 = [
    ("I would like to express my sincere gratitude and deep respect to my supervisor and mentor, ", False),
    ("Ms. Manisha Wadhwa", True),
    (", Assistant Professor, Department of Computer Science, Ram Lal Anand College, University of Delhi, for her invaluable guidance, constant motivation, constructive feedback, and academic support throughout the conceptualisation and execution of this work. Her insightful suggestions significantly contributed to refining the methodology and problem formulation of this research.", False)
]
section_elements.append(make_para(ack_p1, style='Normal', space_after='180'))

ack_p2 = [
    ("I extend my heartfelt thanks to the ", False),
    ("Department of Computer Science", True),
    (" and the ", False),
    ("Principal, Ram Lal Anand College", True),
    (", for providing the necessary infrastructural facilities, computational resources, and academic environment that facilitated this project.", False)
]
section_elements.append(make_para(ack_p2, style='Normal', space_after='180'))

ack_p3 = [
    ("Finally, I wish to thank my peers and family for their continuous encouragement, patience, and support throughout the course of this academic semester.", False)
]
section_elements.append(make_para(ack_p3, style='Normal', space_after='400'))

section_elements.append(make_para([("Sourabh Singh Bisht", True)], style='Normal', space_after='40'))
section_elements.append(make_para([("B.Sc. (Hons.) Computer Science", False)], style='Normal', space_after='40'))
section_elements.append(make_para([("Roll No.: 4019", False)], style='Normal', space_after='200'))


# --- LIST OF FIGURES ---
section_elements.append(make_front_heading("List of Figures", 102, "_Toc_Figures"))

fig_headers = ["Figure No.", "Caption / Description", "Page No."]
fig_rows = [
    ("Figure 1", "A query can follow a multi-step retrieval path (top) or reach the answer directly through one indexed chunk (bottom).", "7"),
    ("Figure 2", "HIPER architecture: query encoding and index probe, feature construction, and the classifier ensemble with decision threshold.", "10"),
]
fig_widths = [1600, 6226, 1200]
section_elements.append(make_list_table(fig_headers, fig_rows, fig_widths))
section_elements.append(make_para([], style='Normal', space_after='200'))


# --- LIST OF TABLES ---
section_elements.append(make_front_heading("List of Tables", 103, "_Toc_Tables"))

tbl_headers = ["Table No.", "Caption / Description", "Page No."]
tbl_rows = [
    ("Table 2", "Gap analysis of the closest related approaches.", "9"),
    ("Table 3", "Summary of the fifteen reviewed studies (Literature Review Matrix).", "9"),
    ("Table 4", "The 28 tabular features across retrieval, cross-interaction, syntactic, and higher-order families.", "11"),
    ("Table 8", "Source datasets and sampling distribution.", "13"),
    ("Table 9", "Label assignment criteria from dual-pipeline execution success.", "13"),
    ("Table 10", "Dataset splits and distribution (Training, Validation, and Test sets).", "14"),
]
tbl_widths = [1600, 6226, 1200]
section_elements.append(make_list_table(tbl_headers, tbl_rows, tbl_widths))
section_elements.append(make_para([], style='Normal', space_after='200'))


# 3. Replace elements 24 to 31 with our new section_elements
# Let's inspect where 1. Introduction is
intro_idx = -1
for idx, child in enumerate(body):
    if child.tag.endswith('p'):
        text = ''.join(child.itertext()).strip()
        if '1. Introduction' in text or (len(child) > 0 and '1' in text and idx >= 24):
            # check if it has bookmarkEnd 0 or Introduction
            if 'Introduction' in text:
                intro_idx = idx
                break

print(f"Found 1. Introduction at index: {intro_idx}")

# Ensure 1. Introduction has pageBreakBefore and starts cleanly
intro_p = body[intro_idx]
intro_pPr = intro_p.find('w:pPr', namespaces)
if intro_pPr is None:
    intro_pPr = sub_el(intro_p, 'pPr')
if intro_pPr.find('w:pageBreakBefore', namespaces) is None:
    sub_el(intro_pPr, 'pageBreakBefore')

# Check if bookmarkStart 0 is in intro_p, if not add it
bm_start = intro_p.find('w:bookmarkStart', namespaces)
if bm_start is None:
    # insert bookmarkStart 0 at beginning of intro_p
    bm_start_el = ET.Element(qn('bookmarkStart'), {qn('id'): '0', qn('name'): '_Toc245814509'})
    intro_p.insert(0, bm_start_el)

# Slice body: elements[:24] + section_elements + elements[intro_idx:]
new_children = list(body[:24]) + section_elements + list(body[intro_idx:])

# Clear body and re-append
body.clear()
for child in new_children:
    body.append(child)

print(f"Total elements in body after: {len(body)}")

# Save modified document.xml back to a new zip file
new_doc_xml = ET.tostring(root, encoding='utf-8', xml_declaration=True)

with zipfile.ZipFile(docx_in, 'r') as zin, zipfile.ZipFile(docx_out, 'w', compression=zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        if item.filename == 'word/document.xml':
            zout.writestr(item, new_doc_xml)
        else:
            zout.writestr(item, zin.read(item.filename))

print(f"Successfully generated: {docx_out}")
