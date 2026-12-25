from backend.algorithm_metrics import seam_curves


def test_curves_ties_and_denominators():
    def candidate(j, anchor, ok, pixel, cnn):
        return dict(i=0,j=j,anchor=anchor,ok=ok,pixel=pixel,cnn=cnn)
    rows=[candidate(1,[0,0],False,3,1),candidate(2,[0,0],True,2,3),
          candidate(2,[50,0],True,2,3),candidate(3,[75,0],False,2,2)]
    result=seam_curves(rows,2,{'pixel':2,'cnn':2.5})
    assert (result['covered'],result['queries'],result['positives'])==(1,2,2)
    pixel=result['series']['pixel']
    cnn=result['series']['cnn']
    assert [p['rate'] for p in pixel['top']]==[.5,1]
    assert cnn['top'][0]['rate']==1
    assert [p['accepted'] for p in pixel['pr']]==[1,4]
    assert pixel['deployment']==dict(threshold=2,tp=2,accepted=4,recall=1,precision=.5)
    assert cnn['deployment']['precision']==1 and cnn['deployment']['recall']==1
    empty=seam_curves([],0,{'pixel':2,'cnn':2.5})
    assert empty['queries']==0 and empty['series']['pixel']['deployment']['precision'] is None
