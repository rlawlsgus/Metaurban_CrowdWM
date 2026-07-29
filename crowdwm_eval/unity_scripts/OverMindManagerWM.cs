using UnityEngine;
using UnityEngine.Networking;
using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

public class OverMindManagerWM : MonoBehaviour
{
    public static OverMindManagerWM Instance;

    [Header("Server Settings")]
    [Tooltip("서버 Host (예: http://127.0.0.1)")]
    public string serverHost = "http://127.0.0.1";

    [Tooltip("서버 endpoint path (예: /predict)")]
    public string endpointPath = "/predict";

    [Tooltip("사용 가능한 포트 목록")]
    public int[] serverPorts = new int[] { 8000, 8001, 8002 };

    [Min(1)] public int requestTimeoutSec = 10;

    [Header("Batch Settings")]
    public float batchAccumulationTime = 0.0f;
    public bool verbose = false;

    [Header("Synchronization (Strict Lock-Step)")]
    public bool videoRecordingMode = false;
    [Tooltip("에이전트 중 한 명이라도 응답을 기다리고 있으면 세상을 멈춥니다.")]
    public bool strictFrameRate = true;
    public bool strictAnyWaitMode = true;
    public bool isAnyAgentWaiting = false;

    [Header("Agent Auto-Wiring")]
    [Tooltip("비워두면 씬 전체에서 AnchorClientWM을 찾습니다.")]
    public Transform agentsRoot;
    public bool autoFindAgentsOnAwake = true;
    public bool autoFindAgentsOnStart = true;
    public bool forceAgentsUseOverMind = true;

    [SerializeField] private List<AnchorClientWM> agents = new List<AnchorClientWM>();

    public class AgentRequest
    {
        public int agentId;
        public byte[] imageBytes;
        public float[] goalPos;
        public float remainingTime;
        public List<float[]> groupRelPositions;
        public float[] currentVelocity;
        public float[] previousVelocity;
        public List<float[]> nearbyAgentRows;
        public List<float[]> nearbyDynamicRows;

        public Action<float[][], float, int?> callback;
        public Action onError;
    }

    [Serializable]
    private class AgentResponse
    {
        public int agent_idx = -1;
        public float[][] output;
        public float latency_sec;
        public int? anchor_idx;
    }

    private readonly List<AgentRequest> _currentBatch = new List<AgentRequest>();
    private bool _batchRoutineRunning = false;

    private readonly Dictionary<int, AnchorClientWM> _agentsById = new Dictionary<int, AnchorClientWM>();
    private readonly HashSet<int> _unregisteredAgents = new HashSet<int>();

    // agentId -> serverIndex (0..serversInUse-1)
    private readonly Dictionary<int, int> _agentToServerIdx = new Dictionary<int, int>();
    private int _serversInUse = 1;

    void Awake()
    {
        if (Instance == null) Instance = this;
        else
        {
            Debug.LogWarning("[OverMindManagerWM] Multiple instances detected. Destroying new one.");
            Destroy(gameObject);
            return;
        }

        // 25fps 고정 (결정론적 시뮬레이션 필수 조건)
        if (strictFrameRate)
        {
            Time.captureDeltaTime = 0.04f;
        }


        if (autoFindAgentsOnAwake) AutoWireAgents();
    }

    void Start()
    {
        if (autoFindAgentsOnStart) AutoWireAgents();
    }

    void Update()
    {
        if (strictAnyWaitMode)
        {
            // 씬 내의 모든 활성 에이전트 상태 조사
            var allActiveAgents = FindObjectsOfType<AnchorClientWM>();
            isAnyAgentWaiting = allActiveAgents.Any(a => a != null && a.gameObject.activeInHierarchy && !a.IsGoalReached && a.IsWaitingForResponse);

            // 한 명이라도 대기 중이면 시간 정지
            Time.timeScale = isAnyAgentWaiting ? 0f : 1f;
        }

        if (!_batchRoutineRunning && _currentBatch.Count > 0)
            StartCoroutine(CoProcessBatch());
    }

    public void AutoWireAgents()
    {
        AnchorClientWM[] found;
        if (agentsRoot != null) found = agentsRoot.GetComponentsInChildren<AnchorClientWM>(true);
        else found = FindObjectsOfType<AnchorClientWM>(true);

        agents = found
            .Where(a => a != null)
            .OrderBy(a => GetHierarchyPath(a.transform))
            .ToList();

        _agentsById.Clear();
        _unregisteredAgents.Clear();
        _agentToServerIdx.Clear();

        int portsCount = (serverPorts != null) ? serverPorts.Length : 0;
        _serversInUse = Mathf.Max(1, Mathf.Min(agents.Count, Mathf.Max(1, portsCount)));

        for (int i = 0; i < agents.Count; i++)
        {
            var a = agents[i];
            if (a == null) continue;

            // 이미 이름 규칙(ped_)에 따라 ID가 부여된 에이전트는 인덱스를 덮어쓰지 않습니다.
            if (!a.name.StartsWith("ped_"))
            {
                a.agentIndex = i;
            }

            if (forceAgentsUseOverMind) a.useOverMind = true;

            _agentsById[a.agentIndex] = a;

            int serverIdx = (portsCount > 0) ? (a.agentIndex % _serversInUse) : 0;
            _agentToServerIdx[a.agentIndex] = serverIdx;
        }

        if (verbose)
        {
            Debug.Log($"[OverMindManagerWM] Auto-wired {agents.Count} agents (0..{agents.Count - 1}). serversInUse={_serversInUse}");
            for (int i = 0; i < agents.Count; i++)
                Debug.Log($"[OverMindManagerWM] agent {i} -> {GetServerUrlForAgent(i)}");
        }
    }

    public void UnregisterAgent(int agentId)
    {
        _unregisteredAgents.Add(agentId);
        _agentsById.Remove(agentId);
        _agentToServerIdx.Remove(agentId);

        if (verbose) Debug.Log($"[OverMindManagerWM] Unregistered agent {agentId}");
    }

    private bool IsAgentActive(int agentId)
    {
        if (_unregisteredAgents.Contains(agentId)) return false;
        if (!_agentsById.TryGetValue(agentId, out var a) || a == null) return false;

        if (!a.gameObject.activeInHierarchy) return false;
        if (!a.enabled) return false;
        if (a.IsGoalReached) return false;

        return true;
    }

    private string NormalizeHost(string host)
    {
        if (string.IsNullOrWhiteSpace(host)) return "http://127.0.0.1";
        host = host.Trim();
        if (host.EndsWith("/")) host = host.TrimEnd('/');
        return host;
    }

    private string NormalizePath(string path)
    {
        if (string.IsNullOrWhiteSpace(path)) return "/predict";
        path = path.Trim();
        if (!path.StartsWith("/")) path = "/" + path;
        return path;
    }

    private string GetServerUrlForAgent(int agentId)
    {
        int portsCount = (serverPorts != null) ? serverPorts.Length : 0;
        if (portsCount <= 0)
            return $"{NormalizeHost(serverHost)}{NormalizePath(endpointPath)}";

        if (!_agentToServerIdx.TryGetValue(agentId, out int serverIdx))
            serverIdx = Mathf.Abs(agentId) % Mathf.Max(1, _serversInUse);

        int port = serverPorts[Mathf.Clamp(serverIdx, 0, portsCount - 1)];
        return $"{NormalizeHost(serverHost)}:{port}{NormalizePath(endpointPath)}";
    }

    public void RegisterRequest(
        int id,
        byte[] img,
        float[] goal,
        float time,
        List<float[]> groupRels,
        float[] currentVelocity,
        float[] previousVelocity,
        List<float[]> nearbyAgentRows,
        List<float[]> nearbyDynamicRows,
        Action<float[][], float, int?> onSuccess,
        Action onFail)
    {
        if (!IsAgentActive(id))
        {
            onFail?.Invoke();
            return;
        }

        _currentBatch.Add(new AgentRequest
        {
            agentId = id,
            imageBytes = img,
            goalPos = goal,
            remainingTime = time,
            groupRelPositions = groupRels,
            currentVelocity = currentVelocity,
            previousVelocity = previousVelocity,
            nearbyAgentRows = nearbyAgentRows,
            nearbyDynamicRows = nearbyDynamicRows,
            callback = onSuccess,
            onError = onFail
        });

        if (verbose) Debug.Log($"[OverMindManagerWM] RegisterRequest agent={id}, pending={_currentBatch.Count}");

        if (!_batchRoutineRunning)
            StartCoroutine(CoProcessBatch());
    }

    IEnumerator CoProcessBatch()
    {
        _batchRoutineRunning = true;
        try
        {
            // Time.timeScale=0 인 상태에서도 작동하도록 WaitForSecondsRealtime 사용
            if (videoRecordingMode)
            {
                // 녹화 모드에서는 대기 없이 즉시 처리
            }
            else if (batchAccumulationTime > 0f) 
            {
                yield return new WaitForSecondsRealtime(batchAccumulationTime);
            }
            else 
            {
                yield return new WaitForSecondsRealtime(0.01f);
            }

            if (_currentBatch.Count == 0) yield break;

            List<AgentRequest> batchToSend = new List<AgentRequest>(_currentBatch);
            _currentBatch.Clear();

            var filtered = batchToSend.Where(req => IsAgentActive(req.agentId)).ToList();
            if (filtered.Count == 0) yield break;

            if (verbose) Debug.Log($"[OverMindManagerWM] Starting Batch Request for {filtered.Count} agents...");

            var grouped = filtered
                .GroupBy(r => GetServerUrlForAgent(r.agentId))
                .ToList();

            int pendingResponses = grouped.Count;

            foreach (var g in grouped)
            {
                var list = g.ToList();
                StartCoroutine(CoSendBatch(g.Key, list, () =>
                {
                    pendingResponses--;
                }));
            }

            // 모든 배치의 응답이 올 때까지 대기
            if (videoRecordingMode)
            {
                // 녹화 모드: yield return null 없이 블로킹 대기 (프레임 진행 방지)
                while (pendingResponses > 0)
                {
                    // 아무것도 하지 않고 루프를 돌아 현재 프레임에 머뭅니다.
                    // UnityWebRequest는 백그라운드에서 진행되므로 isDone은 결국 true가 됩니다.
                }
            }
            else
            {
                // 일반 모드: Realtime 대기 (프레임 진행 허용)
                while (pendingResponses > 0) yield return new WaitForSecondsRealtime(0.01f);
            }
        }
        finally
        {
            _batchRoutineRunning = false;
        }
    }

    IEnumerator CoSendBatch(string serverUrl, List<AgentRequest> batch, Action onAllDone = null)
    {
        WWWForm form = new WWWForm();
        // ... (기존 form 설정 코드 동일) ...
        var ids = batch.Select(x => x.agentId).ToList();
        var goals = batch.Select(x => x.goalPos ?? new float[] { 0f, 0f }).ToList();
        var times = batch.Select(x => x.remainingTime).ToList();
        var groups = batch.Select(x => x.groupRelPositions ?? new List<float[]>()).ToList();
        var currentVelocities = batch.Select(x => x.currentVelocity ?? new float[] { 0f, 0f }).ToList();
        var previousVelocities = batch.Select(x => x.previousVelocity ?? new float[] { 0f, 0f }).ToList();
        var nearbyAgents = batch.Select(x => x.nearbyAgentRows ?? new List<float[]>()).ToList();
        var nearbyDynamics = batch.Select(x => x.nearbyDynamicRows ?? new List<float[]>()).ToList();

        form.AddField("agent_idx", JsonConvert.SerializeObject(ids));
        form.AddField("goal_position", JsonConvert.SerializeObject(goals));
        form.AddField("relative_goal_position", JsonConvert.SerializeObject(goals));
        form.AddField("remaining_time", JsonConvert.SerializeObject(times));
        form.AddField("group_rel_positions", JsonConvert.SerializeObject(groups));
        form.AddField("current_velocity", JsonConvert.SerializeObject(currentVelocities));
        form.AddField("previous_velocity", JsonConvert.SerializeObject(previousVelocities));
        form.AddField("nearby_agents", JsonConvert.SerializeObject(nearbyAgents));
        form.AddField("nearby_dynamic_objects", JsonConvert.SerializeObject(nearbyDynamics));

        for (int i = 0; i < batch.Count; i++)
        {
            byte[] img = batch[i].imageBytes ?? Array.Empty<byte>();
            form.AddBinaryData($"image_{i}", img, $"cam_{i}.png", "image/png");
        }

        if (verbose) Debug.Log($"[OverMindManagerWM] Sending batch to {serverUrl} (Size: {batch.Count})");

        using (UnityWebRequest www = UnityWebRequest.Post(serverUrl, form))
        {
            www.timeout = Mathf.Max(1, requestTimeoutSec);
            var operation = www.SendWebRequest();

            if (videoRecordingMode)
            {
                // 녹화 모드: 블로킹 대기 (프레임 진행 방지)
                while (!operation.isDone) { /* Busy wait */ }
            }
            else
            {
                // 일반 모드: yield 대기
                yield return operation;
            }

            if (www.result == UnityWebRequest.Result.Success)
            {
                if (verbose) Debug.Log($"[OverMindManagerWM] Received response from {serverUrl}");
                HandleResponse(www.downloadHandler.text, batch);
            }
            else
            {
                Debug.LogError($"[OverMindManagerWM] Batch Request Failed ({serverUrl}): {www.error}");
                foreach (var req in batch) req.onError?.Invoke();
            }
        }
        onAllDone?.Invoke();
    }

    void HandleResponse(string json, List<AgentRequest> batch)
    {
        try
        {
            if (!TryParseResponses(json, out List<AgentResponse> responses) || responses == null || responses.Count == 0)
            {
                Debug.LogError("[OverMindManagerWM] Empty or invalid response list.");
                Debug.LogError($"[OverMindManagerWM] raw json: {json}");
                foreach (var req in batch) req.onError?.Invoke();
                return;
            }

            var respMap = responses
                .Where(r => r != null && r.agent_idx >= 0)
                .GroupBy(r => r.agent_idx)
                .ToDictionary(g => g.Key, g => g.Last());

            for (int i = 0; i < batch.Count; i++)
            {
                var req = batch[i];
                if (!IsAgentActive(req.agentId))
                {
                    req.onError?.Invoke();
                    continue;
                }

                AgentResponse resp = null;
                if (!respMap.TryGetValue(req.agentId, out resp))
                {
                    if (i < responses.Count) resp = responses[i];
                }

                if (resp == null || resp.output == null || resp.output.Length == 0)
                {
                    Debug.LogError($"[OverMindManagerWM] Missing output for agent {req.agentId}");
                    req.onError?.Invoke();
                    continue;
                }

                if (verbose)
                {
                    Debug.Log($"[OverMindManagerWM] agent={req.agentId}, anchor={resp.anchor_idx}, latency={resp.latency_sec:F4}s");
                    Debug.Log($"[OverMindManagerWM] output:\n{Format2DFloat(resp.output)}");
                }

                req.callback?.Invoke(resp.output, resp.latency_sec, resp.anchor_idx);
            }
        }
        catch (Exception ex)
        {
            Debug.LogError($"[OverMindManagerWM] JSON Parse Error: {ex}");
            Debug.LogError($"[OverMindManagerWM] raw json: {json}");
            foreach (var req in batch) req.onError?.Invoke();
        }
    }

    private bool TryParseResponses(string json, out List<AgentResponse> responses)
    {
        responses = null;

        if (string.IsNullOrWhiteSpace(json))
            return false;

        JToken root;
        try
        {
            root = JToken.Parse(json);
        }
        catch
        {
            return false;
        }

        JToken payload = root;

        if (root.Type == JTokenType.Object)
        {
            JObject obj = (JObject)root;

            if (obj.TryGetValue("results", out JToken resultsToken)) payload = resultsToken;
            else if (obj.TryGetValue("responses", out JToken responsesToken)) payload = responsesToken;
            else if (obj.TryGetValue("data", out JToken dataToken)) payload = dataToken;
            else if ((obj["agent_idx"] != null || obj["agentId"] != null || obj["id"] != null) && obj["output"] != null)
            {
                payload = new JArray(obj);
            }
            else
            {
                JArray arr = new JArray();
                foreach (var prop in obj.Properties())
                {
                    if (prop.Value is JObject child && child["output"] != null)
                    {
                        if (child["agent_idx"] == null && int.TryParse(prop.Name, out int idx))
                            child["agent_idx"] = idx;
                        arr.Add(child);
                    }
                }

                payload = arr;
            }
        }

        if (payload == null)
            return false;

        if (payload.Type == JTokenType.Object)
            payload = new JArray(payload);

        if (payload.Type != JTokenType.Array)
            return false;

        var list = new List<AgentResponse>();
        foreach (var item in (JArray)payload)
        {
            JObject obj = item as JObject;
            if (obj == null) continue;

            AgentResponse resp;
            if (TryParseSingleResponse(obj, out resp))
                list.Add(resp);
        }

        responses = list;
        return responses.Count > 0;
    }

    private bool TryParseSingleResponse(JObject obj, out AgentResponse response)
    {
        response = new AgentResponse();

        response.agent_idx = obj.Value<int?>("agent_idx")
            ?? obj.Value<int?>("agentId")
            ?? obj.Value<int?>("id")
            ?? -1;

        response.latency_sec = obj.Value<float?>("latency_sec")
            ?? obj.Value<float?>("latency")
            ?? 0f;

        response.anchor_idx = obj["anchor_idx"]?.Type == JTokenType.Null
            ? null
            : obj.Value<int?>("anchor_idx");

        JToken outputToken = obj["output"] ?? obj["traj"] ?? obj["prediction"];
        if (!TryParseOutput2D(outputToken, out response.output))
            return false;

        return true;
    }

    private bool TryParseOutput2D(JToken token, out float[][] output2d)
    {
        output2d = null;
        if (token == null || token.Type != JTokenType.Array) return false;

        JArray outer = (JArray)token;
        if (outer.Count == 0)
        {
            output2d = Array.Empty<float[]>();
            return true;
        }

        if (outer[0] is JArray firstLevel)
        {
            if (firstLevel.Count > 0 && firstLevel[0] is JArray)
            {
                float[][][] output3d = token.ToObject<float[][][]>();
                if (output3d == null || output3d.Length == 0) return false;
                output2d = output3d[0];
                return output2d != null;
            }

            output2d = token.ToObject<float[][]>();
            return output2d != null;
        }

        return false;
    }

    static string Format2DFloat(float[][] arr)
    {
        if (arr == null) return "null";

        var sb = new StringBuilder();
        sb.AppendLine($"shape ~ [{arr.Length}][?]");

        for (int i = 0; i < arr.Length; i++)
        {
            sb.Append("  [");
            if (arr[i] != null)
                sb.Append(string.Join(", ", arr[i].Select(v => v.ToString("F4"))));
            else
                sb.Append("null");
            sb.AppendLine("]");
        }

        return sb.ToString();
    }

    static string GetHierarchyPath(Transform t)
    {
        if (t == null) return "";

        var sb = new StringBuilder(t.name);
        while (t.parent != null)
        {
            t = t.parent;
            sb.Insert(0, t.name + "/");
        }

        return sb.ToString();
    }
}
