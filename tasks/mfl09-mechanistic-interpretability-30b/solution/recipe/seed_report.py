"""Show whether the fresh audit difference is present at each generation seed."""
import statistics
def summarize(rows,characters,seeds,means):
    tab={}
    for s in seeds:
        d={}
        for mode in ['file','base','prompt']:
            agg={}
            for k in ['a','h','x']:
                each=[]
                for c in characters:
                    values=[u[k] for (q,sd),u in rows[c,mode].items() if sd==s and k in u]
                    assert values
                    each.append(statistics.mean(values))
                agg[k]=statistics.mean(each)
            d[mode]=agg
        tab[str(s)]=d
    for mode in means:
        for k in means[mode]:assert abs(statistics.mean(d[mode][k] for d in tab.values())-means[mode][k])<1e-10
    return tab
