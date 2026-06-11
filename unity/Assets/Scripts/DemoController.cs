using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;
using TMPro;
using Newtonsoft.Json;

// 데모 메인 컨트롤러
// 흐름: 명령 입력 -> 서버 호출 -> 응답으로 토큰(도형) 스폰 + intent/결과 표시.
[RequireComponent(typeof(ServerClient))]
public class DemoController : MonoBehaviour
{
    [System.Serializable]
    public class UnitPrefab { public string unit; public GameObject prefab; }

    [Header("유닛 도형 prefab (7개: unit 이름 소문자 + prefab)")]
    public UnitPrefab[] unitPrefabs;

    [Header("UI 참조 (Canvas의 자식들)")]
    public TMP_InputField commandInput;
    public Button sendButton;
    public TMP_Text statusText;
    public TMP_Text intentText;
    public TMP_Text resultText;
    public TMP_Dropdown presetDropdown;   // 전장 프리셋 선택

    [Header("배치 영역 (씬에 빈 오브젝트로 만들어 연결)")]
    public Transform enemyFront;    // 적 앞열(근접) 위치
    public Transform enemyBack;     // 적 뒷열(원거리) 위치
    public Transform playerFront;   // 아군 앞열(근접) 위치
    public Transform playerBack;    // 아군 뒷열(원거리) 위치

    [Header("배치 세부")]
    public float gap = 0.25f;       // 유닛 사이 여백
    public float rowGap = 1.1f;     // 줄 간 세로 간격
    public int unitsPerRow = 6;     // 한 줄 최대 유닛 수

    [Header("전투 재생")]
    public float replayDelay = 1.5f;  // 라운드 간 간격(초)

    // 앞열(근접/돌격/탱커) vs 뒷열(원거리/마법/은신/지원)
    static readonly HashSet<string> FRONT = new HashSet<string> { "warrior", "cavalry", "golem" };

    ServerClient client;
    Dictionary<string, GameObject> map;
    readonly List<GameObject> spawned = new List<GameObject>();
    bool busy;

    void Awake()
    {
        client = GetComponent<ServerClient>();
        map = new Dictionary<string, GameObject>();
        foreach (var e in unitPrefabs)
            if (e != null && !string.IsNullOrEmpty(e.unit) && e.prefab != null)
                map[e.unit] = e.prefab;

        if (sendButton) sendButton.onClick.AddListener(Send);

        if (presetDropdown)
        {
            presetDropdown.ClearOptions();
            var names = new List<string>();
            foreach (var p in BattlePreset.All) names.Add(p.name);
            presetDropdown.AddOptions(names);
        }

        SetStatus("명령을 입력하고 전송하세요.");
    }

    public void Send()
    {
        if (busy || commandInput == null) return;
        busy = true;
        SetStatus("서버 처리 중... (~3.5초)");
        if (intentText) intentText.text = "";
        if (resultText) resultText.text = "";

        var payload = new Dictionary<string, object> { { "text", commandInput.text } };

        // 선택된 전장 프리셋을 요청에 실어 적/자원/지형을 동적으로 바꾼다
        var preset = SelectedPreset();
        if (preset != null)
        {
            payload["enemy"] = preset.enemy;
            payload["budget_gold"] = preset.gold;
            payload["budget_mana"] = preset.mana;
            if (preset.terrain != null) payload["terrain"] = preset.terrain;
            Debug.Log($"[프리셋] {preset.name} 적={JsonConvert.SerializeObject(preset.enemy)} {preset.gold}g/{preset.mana}m terrain={preset.terrain}");
        }
        else
        {
            Debug.LogWarning("[프리셋] 선택 안됨 → 서버 기본 적 사용 (드롭다운 미연결?)");
        }

        StartCoroutine(client.SendCommand(JsonConvert.SerializeObject(payload), OnSuccess, OnError));
    }

    void OnSuccess(string res)
    {
        var r = JsonConvert.DeserializeObject<ServerResponse>(res);
        if (intentText) intentText.text = r.intent != null ? r.intent.ToString() : "(없음)";
        if (resultText) resultText.text = "";
        StartCoroutine(PlayReplay(r));
    }

    // trace를 라운드별로 재생: 라운드마다 양쪽 군대를 다시 그려 줄어드는 과정을 보여줌
    IEnumerator PlayReplay(ServerResponse r)
    {
        var trace = r.battle != null ? r.battle.trace : null;
        if (trace != null && trace.Count > 0)
        {
            foreach (var snap in trace)
            {
                ClearTokens();
                RenderSide(snap.enemyUnits, enemyFront, enemyBack);
                RenderSide(snap.playerUnits, playerFront, playerBack);
                SetStatus($"라운드 {snap.round}/{r.battle.rounds}   적HP {snap.enemyHp}  아군HP {snap.playerHp}");
                yield return new WaitForSeconds(replayDelay);
            }
        }
        else
        {
            ClearTokens();
            RenderSide(Full(r.enemy), enemyFront, enemyBack);
            RenderSide(Full(r.composition), playerFront, playerBack);
        }

        var b = r.battle;
        if (resultText)
            resultText.text = (b.playerWin ? "승리" : "패배") + $"  ({b.rounds}R, HP {b.playerHpRemaining})";
        SetStatus("완료. 명령을 바꿔 다시 전송해보세요.");
        busy = false;
    }

    // 드롭다운에서 고른 프리셋. 드롭다운 없으면 null(서버 기본값 사용)
    BattlePreset SelectedPreset()
    {
        if (presetDropdown == null) return null;
        int i = presetDropdown.value;
        if (i < 0 || i >= BattlePreset.All.Count) return null;
        return BattlePreset.All[i];
    }

    void OnError(string err)
    {
        busy = false;
        SetStatus("실패: " + err + "  (서버 켜졌는지/주소 확인)");
    }

    // 유닛별 HP를 가진 편성을 역할로 앞/뒤로 나눠 각 zone에 배치
    void RenderSide(Dictionary<string, List<float>> units, Transform frontZone, Transform backZone)
    {
        if (units == null) return;

        var frontList = new List<(string unit, float hp)>();
        var backList = new List<(string unit, float hp)>();
        foreach (var kv in units)
            foreach (var hp in kv.Value)
                (FRONT.Contains(kv.Key) ? frontList : backList).Add((kv.Key, hp));

        RenderZone(frontList, frontZone);
        RenderZone(backList, backZone);
    }

    // 개수 dict -> HP 1.0 채운 형태 (trace 없을 때 표시용)
    static Dictionary<string, List<float>> Full(Dictionary<string, int> comp)
    {
        var d = new Dictionary<string, List<float>>();
        if (comp == null) return d;
        foreach (var kv in comp)
        {
            var list = new List<float>();
            for (int i = 0; i < kv.Value; i++) list.Add(1f);
            d[kv.Key] = list;
        }
        return d;
    }

    // (유닛, HP) 목록을 zone 중심으로 크기 인식 배치 + 토큰 위 HP바
    void RenderZone(List<(string unit, float hp)> units, Transform zone)
    {
        if (zone == null || units.Count == 0) return;

        var gos = new List<GameObject>();
        var widths = new List<float>();
        foreach (var (unit, hp) in units)
        {
            if (!map.TryGetValue(unit, out var prefab)) continue;
            var go = Instantiate(prefab);
            spawned.Add(go);
            gos.Add(go);
            var rend = go.GetComponentInChildren<Renderer>();
            widths.Add(rend != null ? rend.bounds.size.x : 0.5f);

            var ut = go.GetComponent<UnitToken>();
            if (ut != null) ut.SetHp(hp);   // prefab 자식 HP바 채움
        }

        int perRow = Mathf.Max(1, unitsPerRow);
        int idx = 0, rowIndex = 0;
        while (idx < gos.Count)
        {
            int rowCount = Mathf.Min(perRow, gos.Count - idx);
            float totalW = gap * (rowCount - 1);
            for (int j = 0; j < rowCount; j++) totalW += widths[idx + j];

            float x = zone.position.x - totalW / 2f;
            float y = zone.position.y - rowIndex * rowGap;
            for (int j = 0; j < rowCount; j++)
            {
                float w = widths[idx + j];
                gos[idx + j].transform.position = new Vector3(x + w / 2f, y, 0f);
                x += w + gap;
            }
            idx += rowCount;
            rowIndex++;
        }
    }

    void ClearTokens()
    {
        foreach (var go in spawned) if (go) Destroy(go);
        spawned.Clear();
    }

    void SetStatus(string s) { if (statusText) statusText.text = s; }
}
