using System.Collections.Generic;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

// 서버 /command 응답을 담는 C# 데이터 구조.
// 서버 JSON이 dict 형태({"golem":3})라 Newtonsoft로 Dictionary에 역직렬화한다.
public class ServerResponse
{
    [JsonProperty("text")] public string text;
    [JsonProperty("intent")] public JObject intent;            // 표시용(원형 보존)
    [JsonProperty("composition")] public Dictionary<string, int> composition;
    [JsonProperty("enemy")] public Dictionary<string, int> enemy;
    [JsonProperty("battle")] public Battle battle;
}

public class Battle
{
    [JsonProperty("rounds")] public int rounds;
    [JsonProperty("player_win")] public bool playerWin;
    [JsonProperty("player_hp_remaining")] public float playerHpRemaining;
    [JsonProperty("survivors")] public Dictionary<string, int> survivors;
    [JsonProperty("trace")] public List<RoundSnap> trace;
}

public class RoundSnap
{
    [JsonProperty("round")] public int round;
    [JsonProperty("player")] public Dictionary<string, int> player;
    [JsonProperty("enemy")] public Dictionary<string, int> enemy;
    [JsonProperty("player_hp")] public float playerHp;
    [JsonProperty("enemy_hp")] public float enemyHp;
    [JsonProperty("player_units")] public Dictionary<string, List<float>> playerUnits;
    [JsonProperty("enemy_units")] public Dictionary<string, List<float>> enemyUnits;
}
