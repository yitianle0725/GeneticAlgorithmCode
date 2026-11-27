// ns-3.45 入门场景：12 节点、14 条双向链路、4 条 UDP 流。
// 仅用于验证拓扑和观测链路；尚未接入 IE-MOEO、DRL 或算力处理模型。
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace ns3;

struct LinkSpec
{
    uint32_t source;
    uint32_t destination;
    std::string rate;
    std::string delay;
};

int
main(int argc, char* argv[])
{
    double offeredMbps = 2.0; // 每条流的应用载荷速率，不是链路带宽。
    double duration = 10.0;
    double cleanup = 3.0;
    uint32_t seed = 1;
    uint64_t run = 1;
    std::string output = "metro";
    CommandLine command(__FILE__);
    command.AddValue("offeredMbps", "Payload rate of each UDP flow, in Mbps", offeredMbps);
    command.AddValue("duration", "Nominal traffic window in seconds", duration);
    command.AddValue("cleanup", "Drain time after traffic stops, in seconds", cleanup);
    command.AddValue("seed", "ns-3 RNG seed", seed);
    command.AddValue("run", "ns-3 RNG run number", run);
    command.AddValue("output", "Output prefix; parent directory must exist", output);
    command.Parse(argc, argv);
    NS_ABORT_MSG_IF(!std::isfinite(offeredMbps) || offeredMbps <= 0,
                    "offeredMbps must be positive and finite");
    NS_ABORT_MSG_IF(!std::isfinite(duration) || duration <= 0.2,
                    "duration must exceed 0.2 seconds");
    NS_ABORT_MSG_IF(!std::isfinite(cleanup) || cleanup <= 0,
                    "cleanup must be positive and finite");
    NS_ABORT_MSG_IF(seed == 0, "seed must be nonzero");
    RngSeedManager::SetSeed(seed);
    RngSeedManager::SetRun(run);

    // A0-A3=0-3，M0-M3=4-7，B0-B3=8-11。
    NodeContainer nodes;
    nodes.Create(12);
    InternetStackHelper internet;
    internet.Install(nodes);
    const std::vector<LinkSpec> links = {
        {0, 4, "20Mbps", "1ms"}, {1, 5, "20Mbps", "1ms"},
        {2, 6, "20Mbps", "1ms"}, {3, 7, "20Mbps", "1ms"},
        {4, 5, "20Mbps", "2ms"}, {5, 6, "20Mbps", "2ms"},
        {6, 7, "20Mbps", "2ms"}, {7, 4, "20Mbps", "2ms"},
        {4, 8, "10Mbps", "5ms"}, {6, 10, "10Mbps", "5ms"},
        {8, 9, "30Mbps", "5ms"}, {9, 10, "30Mbps", "5ms"},
        {10, 11, "30Mbps", "5ms"}, {11, 8, "30Mbps", "5ms"},
    };
    std::ofstream topology(output + "-links.csv");
    NS_ABORT_MSG_IF(!topology, "Cannot open topology output");
    topology << "source,destination,rate,delay,subnet\n";
    for (uint32_t index = 0; index < links.size(); ++index)
    {
        const auto& link = links[index];
        PointToPointHelper helper;
        helper.SetDeviceAttribute("DataRate", StringValue(link.rate));
        helper.SetChannelAttribute("Delay", StringValue(link.delay));
        helper.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", StringValue("100p"));
        NetDeviceContainer devices = helper.Install(nodes.Get(link.source),
                                                    nodes.Get(link.destination));
        std::string subnet = "10.1." + std::to_string(index + 1) + ".0";
        Ipv4AddressHelper address;
        address.SetBase(Ipv4Address(subnet.c_str()), Ipv4Mask("255.255.255.0"));
        address.Assign(devices);
        topology << link.source << ',' << link.destination << ',' << link.rate << ','
                 << link.delay << ',' << subnet << '\n';
    }
    // 默认度量下的最短路基线，不是优化器的任意路径比例分流。
    Ipv4GlobalRoutingHelper::PopulateRoutingTables();

    const double trafficStop = 1.0 + duration;
    Ptr<UniformRandomVariable> startOffset = CreateObject<UniformRandomVariable>();
    startOffset->SetStream(100);
    for (uint32_t flow = 0; flow < 4; ++flow)
    {
        const uint32_t destination = (flow % 2 == 0) ? 10 : 11;
        const uint16_t port = 5000 + flow;
        Ptr<Ipv4> ipv4 = nodes.Get(destination)->GetObject<Ipv4>();
        Ipv4Address destinationAddress = ipv4->GetAddress(1, 0).GetLocal();
        PacketSinkHelper sink("ns3::UdpSocketFactory",
                              InetSocketAddress(Ipv4Address::GetAny(), port));
        ApplicationContainer sinkApplications = sink.Install(nodes.Get(destination));
        sinkApplications.Start(Seconds(0));
        sinkApplications.Stop(Seconds(trafficStop + cleanup));

        UdpClientHelper client(destinationAddress, port);
        client.SetAttribute("PacketSize", UintegerValue(1200));
        client.SetAttribute("MaxPackets", UintegerValue(std::numeric_limits<uint32_t>::max()));
        client.SetAttribute("Interval", TimeValue(Seconds(1200.0 * 8 / (offeredMbps * 1e6))));
        ApplicationContainer sourceApplications = client.Install(nodes.Get(flow));
        sourceApplications.Start(Seconds(1.0 + startOffset->GetValue(0.0, 0.2)));
        sourceApplications.Stop(Seconds(trafficStop));
    }

    FlowMonitorHelper flowHelper;
    Ptr<FlowMonitor> monitor = flowHelper.InstallAll();
    Simulator::Stop(Seconds(trafficStop + cleanup));
    Simulator::Run();
    monitor->CheckForLostPackets();
    monitor->SerializeToXmlFile(output + "-flowmon.xml", true, true);
    Ptr<Ipv4FlowClassifier> classifier = DynamicCast<Ipv4FlowClassifier>(flowHelper.GetClassifier());
    std::ofstream metrics(output + "-flows.csv");
    NS_ABORT_MSG_IF(!metrics, "Cannot open metrics output");
    metrics << "flow_id,source,destination,destination_port,tx_packets,rx_packets,"
               "unreceived_packets,rx_ip_mbps_nominal_window,mean_delay_ms,mean_jitter_ms\n";
    for (const auto& entry : monitor->GetFlowStats())
    {
        const auto tuple = classifier->FindFlow(entry.first);
        const auto& stats = entry.second;
        metrics << entry.first << ',' << tuple.sourceAddress << ',' << tuple.destinationAddress
                << ',' << tuple.destinationPort << ',' << stats.txPackets << ',' << stats.rxPackets
                << ',' << stats.txPackets - stats.rxPackets << ','
                << stats.rxBytes * 8.0 / (duration * 1e6) << ',';
        if (stats.rxPackets > 0)
        {
            metrics << stats.delaySum.GetSeconds() * 1000 / stats.rxPackets;
        }
        metrics << ',';
        if (stats.rxPackets > 1)
        {
            metrics << stats.jitterSum.GetSeconds() * 1000 / (stats.rxPackets - 1);
        }
        metrics << '\n';
    }
    std::cout << "Wrote " << output << "-{links.csv,flows.csv,flowmon.xml}\n";
    Simulator::Destroy();
    return 0;
}
