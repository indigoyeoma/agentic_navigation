"""Source-time target belief, uncertainty and identity regressions."""
from dataclasses import replace
import math
import unittest

from track_fly.belief import BeliefConfig, BeliefTracker, appearance_distance
from track_fly.types import PersonMeasurement, TargetEstimate


NS=1_000_000_000


def measurement(stamp_ns,position=(0.,0.,1.),appearance=(.8,.2),**changes):
    args=dict(stamp_ns=stamp_ns,frame='world',position=position,position_variance=(.01,.01,.01),
              appearance=appearance,confidence=.9,box=(10.,10.,30.,60.),detector_id='1')
    args.update(changes)
    return PersonMeasurement(**args)


class PersonBeliefTest(unittest.TestCase):
    def confirmed(self,config=BeliefConfig()):
        tracker=BeliefTracker(config)
        self.assertEqual(tracker.initialize(measurement(NS),NS).status,'acquiring')
        self.assertEqual(tracker.update([measurement(NS+100_000_000,(.05,0.,1.))],NS+100_000_000).status,'acquiring')
        result=tracker.update([measurement(NS+200_000_000,(.1,0.,1.))],NS+200_000_000)
        self.assertEqual(result.status,'tracking')
        return tracker

    def test_requires_explicit_3d_selection_and_multiple_confirmations(self):
        tracker=BeliefTracker()
        self.assertIsNone(tracker.update([measurement(NS)],NS))
        with self.assertRaises(ValueError):tracker.initialize(measurement(NS+1,position=None),NS+1)
        with self.assertRaises(ValueError):tracker.initialize(measurement(NS+2,confidence=.2),NS+2)
        self.assertIsNone(tracker.estimate)
        self.confirmed()

    def test_position_velocity_and_uncertainty_continue_through_short_loss(self):
        tracker=self.confirmed();seen=tracker.estimate
        lost=tracker.update([],NS+300_000_000,stamp_ns=NS+300_000_000)
        later=tracker.predict(NS+700_000_000)
        self.assertEqual(lost.status,'predicted')
        self.assertEqual(later.last_observed_ns,seen.last_observed_ns)
        self.assertGreater(later.position[0],seen.position[0])
        self.assertGreater(later.position_variance[0],seen.position_variance[0])
        self.assertEqual(later.track_id,seen.track_id)

    def test_three_consistent_matches_reacquire_same_identity_without_using_detector_id(self):
        tracker=self.confirmed();identity=tracker.estimate.track_id
        tracker.update([],NS+300_000_000,stamp_ns=NS+300_000_000)
        for i in range(4,7):
            result=tracker.update([measurement(NS+i*100_000_000,(i*.05,0.,1.),detector_id='new-detector-id')],NS+i*100_000_000)
            self.assertEqual(result.status,'tracking' if i==6 else 'predicted')
            self.assertEqual(result.track_id,identity)
        self.assertEqual(result.last_observed_ns,NS+600_000_000)

    def test_missing_depth_does_not_reset_last_observed_or_invent_an_origin(self):
        tracker=self.confirmed();before=tracker.estimate.last_observed_ns
        result=tracker.update([measurement(NS+300_000_000,position=None)],NS+300_000_000)
        self.assertEqual(result.status,'predicted')
        self.assertEqual(result.last_observed_ns,before)
        self.assertNotEqual(result.position,(0.,0.,0.))

    def test_wrong_appearance_and_far_similar_distractor_cannot_take_over(self):
        tracker=self.confirmed();identity=tracker.estimate.track_id
        tracker.update([],NS+300_000_000,stamp_ns=NS+300_000_000)
        for i in range(4,7):
            observations=[measurement(NS+i*100_000_000,(.2,0.,1.),appearance=(.1,.9)),
                          measurement(NS+i*100_000_000,(8.,0.,1.),appearance=(.8,.2),detector_id='1')]
            result=tracker.update(observations,NS+i*100_000_000)
            self.assertEqual(result.status,'predicted')
            self.assertEqual(result.track_id,identity)
            self.assertLess(result.position[0],1.)
        self.assertEqual(result.last_observed_ns,NS+200_000_000)

    def test_two_plausible_people_require_reselection(self):
        tracker=self.confirmed()
        result=tracker.update([measurement(NS+300_000_000,(.14,-.02,1.)),
                               measurement(NS+300_000_000,(.14,.02,1.))],NS+300_000_000)
        self.assertEqual(result.status,'lost')
        self.assertEqual(result.last_observed_ns,NS+200_000_000)

    def test_timer_prediction_ahead_of_delayed_rgb_does_not_move_posterior_clock(self):
        tracker=self.confirmed()
        timer=tracker.predict(NS+400_000_000)
        observation=measurement(NS+300_000_000,(.15,0.,1.))
        result=tracker.update([observation],NS+410_000_000)
        self.assertEqual(result.last_observed_ns,observation.stamp_ns)
        self.assertEqual(result.stamp_ns,NS+410_000_000)
        self.assertEqual(result.status,'tracking')
        self.assertLess(abs(result.velocity[0]-.5),.2)

    def test_repeated_predictions_do_not_compound_a_repeated_forecast(self):
        a=self.confirmed();b=self.confirmed()
        a.predict(NS+300_000_000);a.predict(NS+400_000_000)
        one=a.predict(NS+600_000_000);two=b.predict(NS+600_000_000)
        self.assertEqual(one.position,two.position)
        self.assertEqual(one.position_variance,two.position_variance)

    def test_replayed_mixed_future_stale_or_wrong_frame_inputs_cannot_update(self):
        tracker=self.confirmed();anchor=tracker.estimate.last_observed_ns
        for packet,now in (([measurement(anchor)],anchor),
                           ([measurement(NS+300_000_000),measurement(NS+300_000_001)],NS+400_000_000),
                           ([measurement(NS+600_000_000)],NS+500_000_000),
                           ([measurement(NS+300_000_000)],NS+900_000_000),
                           ([measurement(NS+950_000_000,frame='camera')],NS+950_000_000)):
            with self.subTest(now=now),self.assertRaises(ValueError):tracker.update(packet,now)
            self.assertEqual(tracker.estimate.last_observed_ns,anchor)

    def test_clock_reversal_fences_track_and_requires_explicit_reinitialization(self):
        tracker=self.confirmed()
        with self.assertRaises(ValueError):tracker.predict(NS+100_000_000)
        self.assertEqual(tracker.estimate.status,'lost')
        result=tracker.update([measurement(NS+300_000_000,(.1,0.,1.))],NS+300_000_000)
        self.assertEqual(result.status,'lost')
        self.assertEqual(tracker.initialize(measurement(NS+400_000_000),NS+400_000_000).track_id,2)

    def test_expired_or_overuncertain_prediction_cannot_auto_reacquire(self):
        tracker=self.confirmed(BeliefConfig(max_position_std_m=10.))
        expired=tracker.predict(NS+3_200_000_001)
        self.assertEqual(expired.status,'lost')
        again=tracker.update([measurement(NS+3_300_000_000,(.1,0.,1.))],NS+3_300_000_000)
        self.assertEqual(again.status,'lost')
        uncertain=self.confirmed(BeliefConfig(max_position_std_m=.2))
        self.assertEqual(uncertain.predict(NS+900_000_000).status,'lost')

    def test_missing_appearance_cannot_confirm_reacquisition_by_detector_id(self):
        tracker=self.confirmed()
        tracker.update([],NS+300_000_000,stamp_ns=NS+300_000_000)
        for i in range(4,7):
            result=tracker.update([measurement(NS+i*100_000_000,(.2,0.,1.),appearance=())],NS+i*100_000_000)
            self.assertEqual(result.status,'predicted')

    def test_a_missing_frame_interrupts_reacquisition_confirmation_run(self):
        tracker=self.confirmed();tracker.update([],NS+300_000_000,stamp_ns=NS+300_000_000)
        tracker.update([measurement(NS+400_000_000,(.2,0.,1.))],NS+400_000_000)
        tracker.update([],NS+500_000_000,stamp_ns=NS+500_000_000)
        for i in (6,7):
            self.assertEqual(tracker.update([measurement(NS+i*100_000_000,(.2,0.,1.))],NS+i*100_000_000).status,'predicted')
        self.assertEqual(tracker.update([measurement(NS+800_000_000,(.2,0.,1.))],NS+800_000_000).status,'tracking')

    def test_stop_clears_prediction_and_next_explicit_selection_has_new_identity(self):
        tracker=self.confirmed();tracker.stop()
        self.assertIsNone(tracker.predict(NS+300_000_000))
        self.assertEqual(tracker.initialize(measurement(NS+400_000_000),NS+400_000_000).track_id,2)

    def test_invalid_dataclasses_and_limits_are_rejected(self):
        for change in ({'max_occlusion_ns':True},{'max_occlusion_ns':20_000_000_000},
                       {'acquire_matches':1},{'appearance_threshold':float('nan')},
                       {'max_speed_m_s':0},{'frame':''}):
            with self.subTest(change=change),self.assertRaises(ValueError):replace(BeliefConfig(),**change)
        for change in ({'position':(float('nan'),0.,1.)},{'position_variance':(0.,1.,1.)},
                       {'stamp_ns':True},{'appearance':(.5,.8)}):
            with self.subTest(change=change),self.assertRaises(ValueError):replace(measurement(NS),**change)

    def test_colour_distance_has_known_identity_and_separation(self):
        self.assertAlmostEqual(appearance_distance((.8,.2),(.8,.2)),0.)
        self.assertEqual(appearance_distance((1.,0.),(0.,1.)),1.)
        self.assertIsNone(appearance_distance((),(.8,.2)))


if __name__=='__main__':unittest.main()
