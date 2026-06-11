using System.Collections.Generic;

// 전장 프리셋: 적 조합 + 자원 + 지형. 선택해서 서버 요청에 실어 보낸다.
// terrain 은 서버 RULES.terrains 키와 일치해야 한다(plains/forest/mountain/river).
// plains 는 보너스가 없어 사실상 중립 → null 로 보내 기본 경로를 탄다.
public class BattlePreset
{
    public string name;
    public Dictionary<string, int> enemy;
    public int gold;
    public int mana;
    public string terrain;   // null 이면 요청에서 생략

    public BattlePreset(string name, Dictionary<string, int> enemy, int gold, int mana, string terrain)
    {
        this.name = name;
        this.enemy = enemy;
        this.gold = gold;
        this.mana = mana;
        this.terrain = terrain;
    }

    static Dictionary<string, int> E(params (string unit, int n)[] units)
    {
        var d = new Dictionary<string, int>();
        foreach (var (unit, n) in units) d[unit] = n;
        return d;
    }

    // 프리셋. 적을 플레이어 예산보다 강하게 줘서 1R 순살이 아니라 2~5R 접전이
    // 나도록 데이터로 튜닝(플레이어는 최적화 우위로 승).
    public static readonly List<BattlePreset> All = new List<BattlePreset>
    {
        new BattlePreset("기본",        E(("cavalry", 4), ("archer", 3), ("mage", 2)),    20, 8,  null),
        new BattlePreset("마법사 군단", E(("mage", 5), ("warrior", 3), ("golem", 1)),     20, 8,  null),
        new BattlePreset("기병 러시",   E(("cavalry", 8), ("warrior", 1)),                20, 8,  null),
        new BattlePreset("탱커 골렘",   E(("golem", 3), ("healer", 2), ("warrior", 3)),   20, 8,  null),
        new BattlePreset("숲 매복",     E(("archer", 4), ("assassin", 3)),                20, 8,  "forest"),
        new BattlePreset("산악 요새",   E(("golem", 2), ("warrior", 4)),                  20, 8,  "mountain"),
        new BattlePreset("강가 전투",   E(("mage", 4), ("warrior", 3)),                   20, 8,  "river"),
        new BattlePreset("소규모 교전", E(("warrior", 2), ("archer", 2)),                 12, 4,  null),
        new BattlePreset("총력전",      E(("warrior", 4), ("mage", 3), ("golem", 2)),     30, 12, null),
    };
}
