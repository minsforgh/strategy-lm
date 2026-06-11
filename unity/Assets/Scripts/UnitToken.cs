using UnityEngine;

// 유닛 토큰 prefab 루트에 붙인다. 자식 HP바(fill)를 ratio(0~1)만큼 왼쪽부터 채운다.
public class UnitToken : MonoBehaviour
{
    public Transform hpFill;   // HP바 채움 부분(자식)

    Vector3 fullScale;
    Vector3 fullPos;
    bool cached;

    public void SetHp(float ratio)
    {
        if (hpFill == null) return;
        if (!cached)
        {
            fullScale = hpFill.localScale;
            fullPos = hpFill.localPosition;
            cached = true;
        }
        ratio = Mathf.Clamp01(ratio);
        hpFill.localScale = new Vector3(fullScale.x * ratio, fullScale.y, fullScale.z);
        // 가운데 피벗이어도 왼쪽 고정으로 줄어들게 위치 보정
        hpFill.localPosition = new Vector3(fullPos.x - fullScale.x * (1f - ratio) / 2f, fullPos.y, fullPos.z);
    }
}
