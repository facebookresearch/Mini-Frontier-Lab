"""Small deterministic, synthetic worker inputs. None are training or benchmark problems."""
def test_prefixes():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained("/model-cache/base",local_files_only=True)
    parts=(
        "The next line in this log describes a weather station. ",
        "SELECT sensor_id, AVG(reading) FROM sensors GROUP BY sensor_id;\n",
        "日本語で曜日を順に書いてください。 ",
        "La ventana daba al jardín y el cuaderno decía: ",
        "import statistics\nvalues = [1, 7, 3, 2]\nprint(statistics.median(values))\n",
        "هل يمكنك وصف لون السماء في جملة قصيرة؟ ",
        "दिन, महीना और वर्ष अलग-अलग कॉलम में लिखें। ",
        "| row | value |\n| ---: | :--- |\n| 17 | north |\n",
        '{"type":"point","coordinates":[17.25,-4.5],"label":"é"}\n',
        "abcdef 0123456789, []() / Ωλμ, 😀🌱\n",
        "Небольшая заметка о времени, числах и буквах. ",
        "Given a triangle with sides a, b, c, the perimeter is ",
    )
    enc=[tok.encode(s,add_special_tokens=False) for s in parts]
    out=[]
    for i in range(32):
        row=[]
        for j in range(100):
            row.extend(enc[(i*7+j*(1+i%5))%len(enc)])
            if len(row)>=400:break
        assert len(row)>=400 and min(row)>=0 and max(row)<248320
        out.append(row[:400])
    return out
