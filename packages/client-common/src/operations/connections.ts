import { Connections as Rpcs, type HarnessConnectionsSnapshot } from "@magnitudedev/sdk";
import { Group } from "@magnitudedev/effect-query";
import { mutation, query, streamQuery } from "./bind";

/** The latest inspection of every supported harness on the machine running Magnitude. */
// A stream holds one of the few HTTP/1.1 connections a browser keeps to the service, so end it promptly once Connections closes.
const WatchHarnessConnections = streamQuery(
  Rpcs.watchHarnessConnections,
  (client) => client.connections.watchHarnessConnections,
  {
    reduce: (_, snapshot): HarnessConnectionsSnapshot => snapshot,
    gcTime: "1 second",
  },
);

// The watch reinspects after every change, so mutations need no query synchronization.
const ConnectHarness = mutation(Rpcs.connectHarness, (client) => client.connections.connectHarness);
const SyncHarnessConnections = mutation(Rpcs.syncHarnessConnections, (client) => client.connections.syncHarnessConnections);
const DisconnectHarness = mutation(Rpcs.disconnectHarness, (client) => client.connections.disconnectHarness);

/** Setup for a harness on the viewer's computer; it depends only on its inputs and the installed models. */
const DescribeHarnessSetup = query(Rpcs.describeHarnessSetup, (client) => client.connections.describeHarnessSetup);

export const Connections = Group.make({
  WatchHarnessConnections,
  ConnectHarness,
  SyncHarnessConnections,
  DisconnectHarness,
  DescribeHarnessSetup,
});
