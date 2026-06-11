using System;
using System.Collections;
using UnityEngine;
using UnityEngine.Networking;

// 서버에 명령을 POST하고 응답 JSON을 콜백으로 돌려준다.
public class ServerClient : MonoBehaviour
{
    [Tooltip("localhost 불가 시 WSL IP로 변경")]
    public string serverUrl = "http://localhost:8000/command";
    public int timeoutSeconds = 30;

    public IEnumerator SendCommand(string requestJson, Action<string> onSuccess, Action<string> onError)
    {
        byte[] body = System.Text.Encoding.UTF8.GetBytes(requestJson);
        using (UnityWebRequest req = new UnityWebRequest(serverUrl, "POST"))
        {
            req.uploadHandler = new UploadHandlerRaw(body);
            req.downloadHandler = new DownloadHandlerBuffer();
            req.SetRequestHeader("Content-Type", "application/json");
            req.timeout = timeoutSeconds;

            yield return req.SendWebRequest();

            if (req.result == UnityWebRequest.Result.Success)
                onSuccess?.Invoke(req.downloadHandler.text);
            else
                onError?.Invoke(req.error);
        }
    }
}
